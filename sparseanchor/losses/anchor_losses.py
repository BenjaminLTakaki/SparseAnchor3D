"""Anchor placement loss functions for SparseAnchor3D.

Implements:
  - coverage_loss: Anchors should be close to GT surface.
  - diversity_loss: Penalize anchors that are too close together.
  - silhouette_loss: Differentiable silhouette via nvdiffrast (optional).
  - total_anchor_loss: Combined coverage + diversity.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

# nvdiffrast is an optional dependency - install from GitHub
try:
    import nvdiffrast.torch as dr
    _HAS_NVDIFFRAST = True
except ImportError:
    _HAS_NVDIFFRAST = False


def coverage_loss(
    anchor_pos: torch.Tensor,
    gt_surface_pts: torch.Tensor,
) -> torch.Tensor:
    """Penalize anchors far from any GT surface point.

    For each anchor, find its distance to the nearest GT surface point.
    Loss = mean over anchors of min-distance-to-surface.

    Args:
        anchor_pos: [B, K, 3] predicted anchor positions in [-1,1]³.
        gt_surface_pts: [B, M, 3] sampled GT surface points.

    Returns:
        Scalar coverage loss.
    """
    # Pairwise distances [B, K, M]
    # anchor_pos: [B, K, 1, 3], gt_surface_pts: [B, 1, M, 3]
    dist = torch.cdist(anchor_pos, gt_surface_pts, p=2)   # [B, K, M]
    # Min over GT points → distance of each anchor to nearest surface point
    min_dist_to_surface, _ = dist.min(dim=-1)              # [B, K]
    return min_dist_to_surface.mean()


def diversity_loss(
    anchor_pos: torch.Tensor,
    min_spacing: float = 0.05,
) -> torch.Tensor:
    """Penalize anchors that are too close to their nearest neighbor.

    Loss = mean(max(0, min_spacing - nn_dist)) for all anchors.

    Args:
        anchor_pos: [B, K, 3] anchor positions.
        min_spacing: Minimum desired distance between any two anchors.

    Returns:
        Scalar diversity loss.
    """
    B, K, _ = anchor_pos.shape

    if K < 2:
        return anchor_pos.new_zeros(1).squeeze()

    # Pairwise distance [B, K, K]
    dist = torch.cdist(anchor_pos, anchor_pos, p=2)  # [B, K, K]

    # Exclude self-distance by setting diagonal to large value
    eye = torch.eye(K, device=anchor_pos.device, dtype=torch.bool)
    dist = dist.masked_fill(eye.unsqueeze(0), float("inf"))

    # Nearest-neighbor distances [B, K]
    nn_dist, _ = dist.min(dim=-1)

    # Penalize distances below threshold
    penalty = F.relu(min_spacing - nn_dist)  # [B, K]
    return penalty.mean()


def silhouette_loss(
    mesh_verts: torch.Tensor,
    mesh_faces: torch.Tensor,
    gt_mask: torch.Tensor,
    camera_matrix: torch.Tensor,
    image_size: Tuple[int, int] = (512, 512),
) -> torch.Tensor:
    """Differentiable silhouette loss using nvdiffrast.

    Renders a binary mask from the mesh and computes soft-IoU loss.
    If nvdiffrast is not installed, returns a zero loss with a warning.

    Args:
        mesh_verts: [V, 4] homogeneous vertices in clip space (after MVP).
        mesh_faces: [F, 3] int32 face indices.
        gt_mask: [B, H, W] ground-truth binary mask.
        camera_matrix: [B, 4, 4] MVP matrix for projecting verts.
        image_size: (H, W) output resolution.

    Returns:
        Scalar silhouette loss.
    """
    if not _HAS_NVDIFFRAST:
        import warnings
        warnings.warn(
            "nvdiffrast not installed — silhouette_loss returns 0. "
            "Install from: https://github.com/NVlabs/nvdiffrast",
            RuntimeWarning,
            stacklevel=2,
        )
        return mesh_verts.new_zeros(1).squeeze()

    B = gt_mask.shape[0]
    H, W = image_size
    device = mesh_verts.device

    # Project vertices to clip space for each batch element
    # mesh_verts: [V, 3] → homogeneous [B, V, 4]
    V = mesh_verts.shape[0]
    ones = torch.ones(V, 1, device=device, dtype=mesh_verts.dtype)
    verts_h = torch.cat([mesh_verts, ones], dim=-1)  # [V, 4]
    # [B, V, 4] = [B, 4, 4] x [B, V, 4]^T
    verts_batch = verts_h.unsqueeze(0).expand(B, -1, -1)  # [B, V, 4]
    verts_clip = torch.bmm(verts_batch, camera_matrix.transpose(1, 2))  # [B, V, 4]

    # nvdiffrast needs faces as contiguous int32
    faces_i32 = mesh_faces.to(torch.int32).contiguous()

    # Rasterize
    glctx = dr.RasterizeGLContext(device=device) if hasattr(dr, "RasterizeGLContext") else dr.RasterizeCudaContext(device=device)

    rast_out, _ = dr.rasterize(glctx, verts_clip, faces_i32, resolution=[H, W])

    # Alpha: 1 where any triangle was rasterized
    pred_alpha = (rast_out[..., 3] > 0).float()  # [B, H, W]

    # Soft IoU loss
    pred = pred_alpha.reshape(B, -1)
    gt = gt_mask.reshape(B, -1).float()

    intersection = (pred * gt).sum(dim=-1)
    union = (pred + gt - pred * gt).sum(dim=-1).clamp(min=1e-8)
    iou = intersection / union
    loss = (1.0 - iou).mean()
    return loss


def total_anchor_loss(
    anchor_pos: torch.Tensor,
    anchor_scale: torch.Tensor,
    gt_surface_pts: torch.Tensor,
    lambda_coverage: float = 1.0,
    lambda_diversity: float = 0.5,
    min_spacing: float = 0.05,
) -> torch.Tensor:
    """Combined anchor placement loss.

    Args:
        anchor_pos: [B, K, 3] anchor positions.
        anchor_scale: [B, K, 1] anchor scales (unused here, reserved for extension).
        gt_surface_pts: [B, M, 3] GT surface point cloud.
        lambda_coverage: Weight for coverage loss.
        lambda_diversity: Weight for diversity loss.
        min_spacing: Minimum spacing for diversity penalty.

    Returns:
        Scalar combined loss.
    """
    cov = coverage_loss(anchor_pos, gt_surface_pts)
    div = diversity_loss(anchor_pos, min_spacing=min_spacing)
    return lambda_coverage * cov + lambda_diversity * div
