"""Top-level SparseAnchor3D model.

Composes DINOv2 backbone, scene decomposer, sparse anchor generator,
and local SDF decoder into a single forward pass that produces all
intermediate outputs needed for loss computation.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from sparseanchor.models.backbone import DINOv2Backbone
from sparseanchor.models.anchor_generator import SparseAnchorGenerator
from sparseanchor.models.sdf_decoder import LocalSDFDecoder
from sparseanchor.models.scene_decomposer import SceneDecomposer
from sparseanchor.utils.camera import rotation_6d_to_matrix


# ---------------------------------------------------------------------------
# Camera estimator
# ---------------------------------------------------------------------------

class CameraEstimator(nn.Module):
    """Estimates camera parameters from the DINOv2 CLS token.

    Output (9 values):
        - fov_degrees (1): scalar field-of-view, passed through softplus
        - rotation_6d (6): 6D rotation representation (Zhou et al. 2019)
        - translation (3): XYZ camera position

    Args:
        in_dim: Input dimension (DINOv2 CLS token = 768).
        hidden_dim: Hidden MLP dimension.
    """

    def __init__(self, in_dim: int = 768, hidden_dim: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 9),
        )
        # Initialize to produce near-identity rotation and reasonable FOV
        nn.init.zeros_(self.mlp[-1].weight)
        bias = torch.zeros(9)
        bias[0] = 2.0   # softplus(2) ≈ 60° FOV
        # 6D rotation identity: [1,0,0, 0,1,0]
        bias[1] = 1.0   # r6d[0]
        bias[5] = 1.0   # r6d[4]
        self.mlp[-1].bias = nn.Parameter(bias)

    def forward(self, cls_token: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            cls_token: [B, 768] CLS token from DINOv2.

        Returns:
            dict with:
              - fov_degrees: [B] field of view in degrees.
              - rotation_matrix: [B, 3, 3] rotation matrix.
              - translation: [B, 3] camera translation.
              - rotation_6d: [B, 6] raw 6D representation.
        """
        raw = self.mlp(cls_token)  # [B, 9]

        fov_raw = raw[:, 0]
        fov_degrees = F.softplus(fov_raw) + 10.0  # [B], in range (10, ~180)

        rotation_6d = raw[:, 1:7]  # [B, 6]
        rotation_matrix = rotation_6d_to_matrix(rotation_6d)  # [B, 3, 3]

        translation = raw[:, 7:10]  # [B, 3]

        return {
            "fov_degrees": fov_degrees,
            "rotation_matrix": rotation_matrix,
            "translation": translation,
            "rotation_6d": rotation_6d,
        }


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class SparseAnchor3DModel(nn.Module):
    """End-to-end SparseAnchor3D model.

    Args:
        n_anchors: Number of sparse anchors per object.
        anchor_dim: Anchor latent dimension.
        feature_dim: Per-anchor feature size.
        n_anchor_layers: CrossAttnBlock layers in anchor generator.
        max_scale: Maximum anchor scale (spatial extent).
        k_neighbors: kNN count in SDF decoder.
        max_objects: Number of object query slots.
        n_classes: Number of object classes (scene-specific).
        sdf_hidden_dim: MLP hidden dim for SDF decoder.
        use_checkpoint: Gradient checkpointing in anchor generator.
    """

    def __init__(
        self,
        n_anchors: int = 256,
        anchor_dim: int = 384,
        feature_dim: int = 64,
        n_anchor_layers: int = 6,
        max_scale: float = 0.3,
        k_neighbors: int = 8,
        max_objects: int = 20,
        n_classes: int = 80,
        sdf_hidden_dim: int = 256,
        use_checkpoint: bool = True,
    ) -> None:
        super().__init__()

        self.max_objects = max_objects
        self.n_anchors = n_anchors

        # Sub-modules
        self.backbone = DINOv2Backbone(freeze=True)

        self.camera_estimator = CameraEstimator(
            in_dim=DINOv2Backbone.EMBED_DIM,
            hidden_dim=256,
        )

        self.scene_decomposer = SceneDecomposer(
            image_feat_dim=DINOv2Backbone.EMBED_DIM,
            dim=256,
            max_objects=max_objects,
            n_classes=n_classes,
        )

        self.anchor_generator = SparseAnchorGenerator(
            image_feat_dim=DINOv2Backbone.EMBED_DIM,
            anchor_dim=anchor_dim,
            feature_dim=feature_dim,
            n_anchors=n_anchors,
            n_layers=n_anchor_layers,
            max_scale=max_scale,
            use_checkpoint=use_checkpoint,
            bbox_input_dim=6,
        )

        self.sdf_decoder = LocalSDFDecoder(
            feature_dim=feature_dim,
            hidden_dim=sdf_hidden_dim,
            k_neighbors=k_neighbors,
        )

    # ------------------------------------------------------------------
    # Helper: extract CLS token
    # ------------------------------------------------------------------

    def _get_cls_token(self, image: torch.Tensor) -> torch.Tensor:
        """Extract CLS token from DINOv2's internal forward.

        Falls back to a mean of patch tokens if CLS is unavailable.
        """
        with torch.no_grad():
            out = self.backbone.dino.forward_features(image)
        if isinstance(out, dict) and "x_norm_clstoken" in out:
            return out["x_norm_clstoken"]  # [B, 768]
        # Fallback: mean of patch tokens
        patch_tokens = self.backbone(image)
        return patch_tokens.mean(dim=1)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        image: torch.Tensor,
        query_points: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        """Full forward pass.

        Args:
            image: [B, 3, H, W] input image (ImageNet-normalized).
            query_points: Optional [B, P, 3] points to query SDF at.
                          If None, SDF decoding is skipped.

        Returns:
            dict with keys:
              - patch_tokens: [B, N, 768]
              - camera: dict(fov_degrees, rotation_matrix, translation)
              - scene_pred: dict(pred_logits, pred_boxes, pred_masks, slot_features)
              - object_anchors: list of K dicts, each with
                  (anchor_pos, anchor_scale, anchor_feat, object_mask)
              - sdf_values: [B*K, P] (if query_points provided, else None)
                  ordered same as object_anchors
        """
        B = image.shape[0]

        # 1. DINOv2 feature extraction
        patch_tokens = self.backbone(image)           # [B, N, 768]
        cls_token = self._get_cls_token(image)        # [B, 768]

        # 2. Camera estimation
        camera = self.camera_estimator(cls_token)

        # 3. Scene decomposition
        scene_pred = self.scene_decomposer(patch_tokens)
        # pred_logits [B, Q, C+1], pred_boxes [B, Q, 6], pred_masks [B, Q, N]

        # 4. Per-object anchor generation — all Q slots in one batched call.
        pred_boxes = scene_pred["pred_boxes"]     # [B, Q, 6]
        pred_masks = scene_pred["pred_masks"]     # [B, Q, N]
        Q = self.max_objects
        N_patches = patch_tokens.shape[1]

        # Build masked features for every slot: [B, Q, N, 768]
        # masked_all[b, q, n, :] = patch_tokens[b, n, :] * pred_masks[b, q, n]
        patch_exp = patch_tokens.unsqueeze(1).expand(-1, Q, -1, -1)  # [B, Q, N, 768]
        masked_all = patch_exp * pred_masks.unsqueeze(-1)             # [B, Q, N, 768]

        # Single generator forward on (B*Q) "images"
        masked_flat = masked_all.reshape(B * Q, N_patches, -1)        # [B*Q, N, 768]
        bbox_flat = pred_boxes.reshape(B * Q, 6)                      # [B*Q, 6]

        pos_flat, scale_flat, feat_flat = self.anchor_generator(
            image_features=masked_flat,
            object_bbox_3d=bbox_flat,
        )
        # pos_flat  [B*Q, K, 3]  →  [B, Q, K, 3]
        # scale_flat [B*Q, K, 1] →  [B, Q, K, 1]
        # feat_flat  [B*Q, K, F] →  [B, Q, K, F]
        pos_bq   = pos_flat.reshape(B, Q, self.n_anchors, 3)
        scale_bq = scale_flat.reshape(B, Q, self.n_anchors, 1)
        feat_bq  = feat_flat.reshape(B, Q, self.n_anchors, -1)

        object_anchors: List[Dict[str, torch.Tensor]] = [
            {
                "anchor_pos":   pos_bq[:, q],    # [B, K, 3]
                "anchor_scale": scale_bq[:, q],  # [B, K, 1]
                "anchor_feat":  feat_bq[:, q],   # [B, K, F]
                "object_mask":  pred_masks[:, q], # [B, N]
            }
            for q in range(Q)
        ]

        # 5. SDF decoding (optional, only if query points provided)
        sdf_values: Optional[torch.Tensor] = None
        if query_points is not None:
            # Decode SDF for each object slot independently
            # Returns list of [B, P] tensors
            sdf_list: List[torch.Tensor] = []
            for anchors in object_anchors:
                sdf = self.sdf_decoder(
                    query_points,
                    anchors["anchor_pos"],
                    anchors["anchor_scale"],
                    anchors["anchor_feat"],
                )
                sdf_list.append(sdf)  # [B, P]
            sdf_values = torch.stack(sdf_list, dim=1)  # [B, Q, P]

        return {
            "patch_tokens": patch_tokens,
            "camera": camera,
            "scene_pred": scene_pred,
            "object_anchors": object_anchors,
            "sdf_values": sdf_values,
        }

    def decode_sdf_for_object(
        self,
        object_idx: int,
        outputs: Dict[str, object],
        query_points: torch.Tensor,
    ) -> torch.Tensor:
        """Decode SDF for a single object slot post-forward.

        Args:
            object_idx: Index into outputs['object_anchors'].
            outputs: Dict from forward().
            query_points: [B, P, 3] query points.

        Returns:
            sdf: [B, P] SDF values.
        """
        anchors = outputs["object_anchors"][object_idx]
        return self.sdf_decoder(
            query_points,
            anchors["anchor_pos"],
            anchors["anchor_scale"],
            anchors["anchor_feat"],
        )

    def extract_scene_mesh(
        self,
        outputs: Dict[str, object],
        resolution: int = 64,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Extract per-object meshes via marching cubes.

        Args:
            outputs: Dict from forward().
            resolution: Grid resolution.

        Returns:
            List of (verts, faces) tensors per object slot.
        """
        from sparseanchor.geometry.marching_cubes import extract_mesh

        meshes: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for anchors in outputs["object_anchors"]:
            sdf_grid = self.sdf_decoder.decode_grid(
                anchors["anchor_pos"],
                anchors["anchor_feat"],
                anchors["anchor_scale"],
                resolution=resolution,
            )
            # Process first element of batch
            sdf_np = sdf_grid[0].cpu().numpy()
            verts, faces, _ = extract_mesh(sdf_np)
            meshes.append((verts, faces))

        return meshes
