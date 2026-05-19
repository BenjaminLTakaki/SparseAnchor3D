"""Local SDF Decoder for SparseAnchor3D.

Each anchor i covers a local volume. For a query point x, we find the
k nearest anchors, aggregate their features (weighted by distance and
scale), then decode SDF value via a small MLP.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalSDFDecoder(nn.Module):
    """Decodes SDF values at arbitrary 3D query points.

    For each query point:
      1. Find k nearest anchors (by Euclidean distance in [-1,1]³).
      2. Compute distance-based weights: w_i = exp(-||x - p_i||² / (2 σ_i²)).
      3. Concatenate weighted-aggregated features + local offset + distance.
      4. Decode with MLP → scalar SDF.

    Args:
        feature_dim: Per-anchor feature dimension (from SparseAnchorGenerator).
        hidden_dim: MLP hidden dimension.
        n_layers: Number of MLP hidden layers.
        k_neighbors: Number of anchors to attend per query point.
        use_skip: If True, add skip connection at midpoint of MLP.
    """

    def __init__(
        self,
        feature_dim: int = 64,
        hidden_dim: int = 256,
        n_layers: int = 5,
        k_neighbors: int = 8,
        use_skip: bool = True,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.k_neighbors = k_neighbors
        self.use_skip = use_skip

        # Input: aggregated feature + local point offset (3) + distance (1)
        in_dim = feature_dim + 3 + 1
        skip_layer = n_layers // 2

        layers: list[nn.Module] = []
        current_dim = in_dim
        for i in range(n_layers):
            # Skip connection: re-inject input at midpoint
            if use_skip and i == skip_layer:
                current_dim = current_dim + in_dim
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.Softplus(beta=10))
            current_dim = hidden_dim

        self.layers = nn.ModuleList(layers)
        self.skip_layer = skip_layer
        self.n_layers = n_layers
        self.in_dim = in_dim

        # Output: scalar SDF
        self.output_head = nn.Linear(hidden_dim, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        """Kaiming init for all layers including output head.

        Near-zero output-head init (common for image decoders) is wrong here:
        it makes ||∇SDF|| ≈ 0 everywhere, pinning eikonal_loss to 1.0 from
        step 0 and collapsing gradient flow through the SDF branch.
        Kaiming gives ||∇SDF|| in a reasonable range (~0.3-3.0) at init.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="linear")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _aggregate(
        self,
        points: torch.Tensor,
        anchor_pos: torch.Tensor,
        anchor_scale: torch.Tensor,
        anchor_feat: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Aggregate local anchor features at query points.

        Args:
            points: [B, P, 3] query points.
            anchor_pos: [B, K, 3] anchor positions.
            anchor_scale: [B, K, 1] anchor scales (σ).
            anchor_feat: [B, K, F] anchor feature embeddings.

        Returns:
            Tuple of:
              - agg_feat: [B, P, F] aggregated features.
              - local_offset: [B, P, 3] offset to nearest anchor.
              - mean_dist: [B, P, 1] mean weighted distance.
        """
        B, P, _ = points.shape
        K = anchor_pos.shape[1]
        k = min(self.k_neighbors, K)

        # Pairwise distances [B, P, K]
        # points: [B, P, 1, 3], anchor_pos: [B, 1, K, 3]
        diff = points.unsqueeze(2) - anchor_pos.unsqueeze(1)  # [B, P, K, 3]
        dist_sq = (diff ** 2).sum(dim=-1)                      # [B, P, K]
        dist = dist_sq.sqrt()                                   # [B, P, K]

        # kNN
        topk_dist_sq, topk_idx = torch.topk(dist_sq, k, dim=-1, largest=False)
        # topk_idx: [B, P, k]

        # Gather scales [B, P, k, 1]
        expanded_idx = topk_idx.unsqueeze(-1).expand(-1, -1, -1, 1)
        topk_scale = torch.gather(
            anchor_scale.unsqueeze(1).expand(-1, P, -1, -1),
            2, expanded_idx
        )  # [B, P, k, 1]
        sigma_sq = (topk_scale.squeeze(-1) ** 2).clamp(min=1e-8)  # [B, P, k]

        # Gaussian weights
        weights = torch.exp(-topk_dist_sq / (2.0 * sigma_sq))    # [B, P, k]
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        # Gather features [B, P, k, F]
        feat_expanded = anchor_feat.unsqueeze(1).expand(-1, P, -1, -1)  # [B,P,K,F]
        idx_feat = topk_idx.unsqueeze(-1).expand(-1, -1, -1, self.feature_dim)
        topk_feat = torch.gather(feat_expanded, 2, idx_feat)            # [B,P,k,F]

        # Weighted feature aggregation
        agg_feat = (topk_feat * weights.unsqueeze(-1)).sum(dim=2)  # [B, P, F]

        # Weighted mean distance (scalar context)
        topk_dist = topk_dist_sq.sqrt()
        mean_dist = (topk_dist * weights).sum(dim=-1, keepdim=True)  # [B, P, 1]

        # Local offset to nearest anchor
        nearest_idx = topk_idx[:, :, :1]  # [B, P, 1]
        nearest_pos = torch.gather(
            anchor_pos.unsqueeze(1).expand(-1, P, -1, -1),
            2,
            nearest_idx.unsqueeze(-1).expand(-1, -1, -1, 3),
        ).squeeze(2)  # [B, P, 3]
        local_offset = points - nearest_pos  # [B, P, 3]

        return agg_feat, local_offset, mean_dist

    def _decode(self, x: torch.Tensor) -> torch.Tensor:
        """Run MLP with optional skip connection.

        Args:
            x: [*, in_dim] input features.

        Returns:
            [*, 1] SDF values.
        """
        x_in = x
        h = x
        layer_count = 0
        for i, layer in enumerate(self.layers):
            if isinstance(layer, nn.Linear):
                if self.use_skip and layer_count == self.skip_layer:
                    h = torch.cat([h, x_in], dim=-1)
                layer_count += 1
            h = layer(h)
        return self.output_head(h)

    def forward(
        self,
        points: torch.Tensor,
        anchor_pos: torch.Tensor,
        anchor_scale: torch.Tensor,
        anchor_feat: torch.Tensor,
    ) -> torch.Tensor:
        """Decode SDF values at query points.

        Args:
            points: [B, P, 3] query points in [-1, 1]³ (requires_grad for eikonal).
            anchor_pos: [B, K, 3] anchor positions.
            anchor_scale: [B, K, 1] anchor scales.
            anchor_feat: [B, K, F] anchor features.

        Returns:
            sdf_values: [B, P] predicted SDF values.
        """
        agg_feat, local_offset, mean_dist = self._aggregate(
            points, anchor_pos, anchor_scale, anchor_feat
        )

        # Build MLP input [B, P, F+3+1]
        mlp_in = torch.cat([agg_feat, local_offset, mean_dist], dim=-1)

        sdf = self._decode(mlp_in).squeeze(-1)  # [B, P]
        return sdf

    @torch.no_grad()
    def decode_grid(
        self,
        anchor_pos: torch.Tensor,
        anchor_feat: torch.Tensor,
        anchor_scale: torch.Tensor,
        resolution: int = 64,
        chunk_size: int = 4096,
    ) -> torch.Tensor:
        """Evaluate SDF on a dense resolution³ grid.

        Chunks the grid to stay memory-bounded (< 8 GB VRAM at float32).

        Args:
            anchor_pos: [B, K, 3] anchor positions.
            anchor_feat: [B, K, F] anchor features.
            anchor_scale: [B, K, 1] anchor scales.
            resolution: Grid resolution (same for all 3 dims).
            chunk_size: Max number of grid points per forward pass.

        Returns:
            sdf_grid: [B, res, res, res] float SDF values.
        """
        B = anchor_pos.shape[0]
        device = anchor_pos.device

        # Build grid coordinates in [-1, 1]³
        coords_1d = torch.linspace(-1.0, 1.0, resolution, device=device)
        grid_z, grid_y, grid_x = torch.meshgrid(
            coords_1d, coords_1d, coords_1d, indexing="ij"
        )
        # [res³, 3]
        grid_pts = torch.stack(
            [grid_x.flatten(), grid_y.flatten(), grid_z.flatten()], dim=-1
        )
        total_pts = grid_pts.shape[0]  # res³

        sdf_flat = torch.zeros(B, total_pts, device=device, dtype=torch.float32)

        for start in range(0, total_pts, chunk_size):
            end = min(start + chunk_size, total_pts)
            pts_chunk = grid_pts[start:end].unsqueeze(0).expand(B, -1, -1)  # [B,C,3]

            chunk_sdf = self.forward(pts_chunk, anchor_pos, anchor_scale, anchor_feat)
            sdf_flat[:, start:end] = chunk_sdf

        sdf_grid = sdf_flat.reshape(B, resolution, resolution, resolution)
        return sdf_grid
