"""Sparse Anchor Generator with cross-attention blocks.

Implements SparseAnchorGenerator that refines K learned anchor queries
by attending to DINOv2 patch features. Outputs per-anchor position,
scale, and feature embedding.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class CrossAttnBlock(nn.Module):
    """Single cross-attention + self-attention + FFN block.

    Uses F.scaled_dot_product_attention for FlashAttention-2 compatibility.

    Args:
        dim: Token embedding dimension.
        n_heads: Number of attention heads.
        mlp_ratio: FFN hidden dim multiplier.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        dim: int = 384,
        n_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim ** -0.5

        # Cross-attention: queries from anchor latents, keys/values from image
        self.norm_q_cross = nn.LayerNorm(dim)
        self.norm_kv_cross = nn.LayerNorm(dim)
        self.q_cross = nn.Linear(dim, dim, bias=False)
        self.k_cross = nn.Linear(dim, dim, bias=False)
        self.v_cross = nn.Linear(dim, dim, bias=False)
        self.proj_cross = nn.Linear(dim, dim, bias=False)

        # Self-attention among anchor queries
        self.norm_self = nn.LayerNorm(dim)
        self.q_self = nn.Linear(dim, dim, bias=False)
        self.k_self = nn.Linear(dim, dim, bias=False)
        self.v_self = nn.Linear(dim, dim, bias=False)
        self.proj_self = nn.Linear(dim, dim, bias=False)

        # FFN
        hidden = int(dim * mlp_ratio)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

        self.dropout = nn.Dropout(dropout)

    # ------------------------------------------------------------------
    # Attention helpers
    # ------------------------------------------------------------------

    def _sdp_attn(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run scaled dot-product attention, reshaping to multi-head format."""
        B, Nq, D = q.shape
        Nk = k.shape[1]

        q = q.reshape(B, Nq, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, Nk, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, Nk, self.n_heads, self.head_dim).transpose(1, 2)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(B, Nq, D)
        return out

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        queries: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            queries: [B, Q, dim] anchor latent tokens.
            context: [B, N, dim] image patch tokens (projected to dim).
            context_mask: Optional [B, 1, 1, N] boolean mask (True = ignore).

        Returns:
            Updated queries [B, Q, dim].
        """
        # --- Cross-attention ---
        residual = queries
        q_norm = self.norm_q_cross(queries)
        c_norm = self.norm_kv_cross(context)

        q = self.q_cross(q_norm)
        k = self.k_cross(c_norm)
        v = self.v_cross(c_norm)

        cross_out = self._sdp_attn(q, k, v, attn_mask=context_mask)
        queries = residual + self.dropout(self.proj_cross(cross_out))

        # --- Self-attention ---
        residual = queries
        q_norm = self.norm_self(queries)
        q = self.q_self(q_norm)
        k = self.k_self(q_norm)
        v = self.v_self(q_norm)

        self_out = self._sdp_attn(q, k, v)
        queries = residual + self.dropout(self.proj_self(self_out))

        # --- FFN ---
        queries = queries + self.ff(self.norm_ff(queries))

        return queries


class SparseAnchorGenerator(nn.Module):
    """Predicts sparse 3D anchor positions, scales, and feature embeddings.

    Architecture:
        1. Project DINOv2 features (768-D) to anchor_dim.
        2. Initialize Q anchor queries as learnable parameters.
        3. Optionally condition queries on object bounding box via small MLP.
        4. Run n_layers of CrossAttnBlock.
        5. Head branches: position (tanh), scale (sigmoid * max_scale), features.

    Args:
        image_feat_dim: Dimension of incoming image features (768 for DINOv2-B).
        anchor_dim: Internal query dimension.
        feature_dim: Output feature dimension per anchor.
        n_anchors: Number of sparse anchors K.
        n_layers: Number of CrossAttnBlock layers.
        n_heads: Attention heads.
        max_scale: Maximum anchor scale (tanh-bounded in [0, max_scale]).
        use_checkpoint: Enable gradient checkpointing during training.
        bbox_input_dim: If > 0, encode a 3D bbox vector of this dim and add
                        to anchor queries (optional conditioning).
    """

    def __init__(
        self,
        image_feat_dim: int = 768,
        anchor_dim: int = 384,
        feature_dim: int = 64,
        n_anchors: int = 256,
        n_layers: int = 6,
        n_heads: int = 8,
        max_scale: float = 0.3,
        use_checkpoint: bool = True,
        bbox_input_dim: int = 6,
    ) -> None:
        super().__init__()
        self.n_anchors = n_anchors
        self.anchor_dim = anchor_dim
        self.feature_dim = feature_dim
        self.max_scale = max_scale
        self.use_checkpoint = use_checkpoint

        # Project DINOv2 features to anchor_dim
        self.feat_proj = nn.Sequential(
            nn.Linear(image_feat_dim, anchor_dim),
            nn.LayerNorm(anchor_dim),
        )

        # Learnable anchor queries
        self.anchor_queries = nn.Parameter(
            torch.randn(n_anchors, anchor_dim) * 0.02
        )

        # Optional bbox conditioning MLP
        if bbox_input_dim > 0:
            self.bbox_mlp: Optional[nn.Module] = nn.Sequential(
                nn.Linear(bbox_input_dim, anchor_dim),
                nn.GELU(),
                nn.Linear(anchor_dim, anchor_dim),
            )
        else:
            self.bbox_mlp = None

        # Cross-attention blocks
        self.blocks = nn.ModuleList([
            CrossAttnBlock(dim=anchor_dim, n_heads=n_heads)
            for _ in range(n_layers)
        ])

        # Output heads
        self.pos_head = nn.Sequential(
            nn.LayerNorm(anchor_dim),
            nn.Linear(anchor_dim, 3),
        )
        self.scale_head = nn.Sequential(
            nn.LayerNorm(anchor_dim),
            nn.Linear(anchor_dim, 1),
        )
        self.feat_head = nn.Sequential(
            nn.LayerNorm(anchor_dim),
            nn.Linear(anchor_dim, feature_dim),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Selective zero-init: only scale_head gets zero-init (sigmoid → 0.5*max_scale is fine).
        pos_head and feat_head use Kaiming so anchors start spread and features are non-trivial.

        Zero-initing pos_head collapses all 256 anchors to origin (tanh(0)=0), triggering
        immediate diversity loss saturation. Zero-initing feat_head zeroes 64 of 68 SDF
        decoder input dims, making eikonal gradients effectively zero.
        """
        # Scale head: zero init is fine — sigmoid(0)*max_scale = 0.5*max_scale
        last = [m for m in self.scale_head.modules() if isinstance(m, nn.Linear)][-1]
        nn.init.zeros_(last.weight)
        if last.bias is not None:
            nn.init.zeros_(last.bias)

    def _run_block(
        self,
        block: CrossAttnBlock,
        queries: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Run a single block, optionally with gradient checkpointing."""
        if self.use_checkpoint and self.training:
            # checkpoint requires all inputs to be tensors
            def _fwd(q: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
                return block(q, c, context_mask)
            return checkpoint(_fwd, queries, context, use_reentrant=False)
        return block(queries, context, context_mask)

    def forward(
        self,
        image_features: torch.Tensor,
        object_bbox_3d: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate sparse anchors from image features.

        Args:
            image_features: [B, N_patches, 768] DINOv2 patch tokens.
            object_bbox_3d: Optional [B, 6] bounding box (cx,cy,cz,sx,sy,sz)
                            for per-object conditioning.
            context_mask: Optional [B, 1, 1, N] bool mask (True = masked out).

        Returns:
            Tuple of:
              - anchor_pos: [B, K, 3] positions in [-1, 1]³.
              - anchor_scale: [B, K, 1] scales in (0, max_scale].
              - anchor_feat: [B, K, feature_dim] local feature embeddings.
        """
        B = image_features.shape[0]

        # Project image features
        context = self.feat_proj(image_features)  # [B, N, anchor_dim]

        # Expand learned queries to batch
        queries = self.anchor_queries.unsqueeze(0).expand(B, -1, -1)  # [B, K, D]

        # Optional bbox conditioning
        if object_bbox_3d is not None and self.bbox_mlp is not None:
            bbox_emb = self.bbox_mlp(object_bbox_3d)   # [B, anchor_dim]
            queries = queries + bbox_emb.unsqueeze(1)   # broadcast over K

        # Run cross-attention blocks
        for block in self.blocks:
            queries = self._run_block(block, queries, context, context_mask)

        # Decode heads
        anchor_pos = torch.tanh(self.pos_head(queries))          # [B, K, 3]
        anchor_scale = (
            torch.sigmoid(self.scale_head(queries)) * self.max_scale
        )                                                          # [B, K, 1]
        anchor_feat = self.feat_head(queries)                     # [B, K, feat_dim]

        return anchor_pos, anchor_scale, anchor_feat


@torch.no_grad()
def revive_dead_anchors(
    gen: "SparseAnchorGenerator",
    optimizer: torch.optim.Optimizer,
    grad_norms: torch.Tensor,       # [K] per-anchor gradient magnitudes
    dead_threshold: float = 1e-6,
) -> int:
    """Reinitialize dead anchors and clear their Adam state.

    An anchor is "dead" if its gradient magnitude w.r.t. anchor_pos is below
    dead_threshold — it was not in any query's top-k and received no signal.

    Resets the learnable anchor_queries embedding for dead anchors to the mean
    of live anchors (+ small noise), and also zeros their Adam exp_avg /
    exp_avg_sq so stale momentum doesn't immediately destabilize them.

    Returns the number of anchors revived. Call every N steps (e.g. 500).
    """
    dead_mask = grad_norms < dead_threshold  # [K]
    n_dead = int(dead_mask.sum().item())
    if n_dead == 0:
        return 0

    dead_idx = dead_mask.nonzero(as_tuple=True)[0]
    live_mask = ~dead_mask
    param = gen.anchor_queries  # [K, anchor_dim]

    live_mean = (param[live_mask].mean(dim=0)
                 if live_mask.sum() > 0
                 else torch.zeros(param.shape[1], device=param.device))

    param.data[dead_idx] = (
        live_mean.unsqueeze(0)
        + torch.randn(n_dead, param.shape[1], device=param.device) * 0.02
    )

    # Clear stale Adam state for revived indices so momentum doesn't fight revival
    state = optimizer.state.get(param)
    if state is not None:
        for key in ("exp_avg", "exp_avg_sq"):
            if key in state:
                state[key][dead_idx] = 0.0

    return n_dead
