"""SDF-related loss functions for SparseAnchor3D.

Implements:
  - sdf_loss: Near-surface weighted L1.
  - eikonal_loss: Enforces ||∇SDF|| = 1.
  - normal_loss: Cosine similarity between predicted and GT surface normals.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def sdf_loss(
    pred_sdf: torch.Tensor,
    gt_sdf: torch.Tensor,
    near_surface_weight: float = 10.0,
) -> torch.Tensor:
    """Weighted L1 SDF loss, upweighted near the zero level set.

    Weight = exp(-|gt_sdf| * near_surface_weight), so samples with gt_sdf≈0
    contribute most.

    Args:
        pred_sdf: [B, P] predicted SDF values.
        gt_sdf: [B, P] ground-truth SDF values.
        near_surface_weight: Controls how sharply weights fall off with distance.

    Returns:
        Scalar loss.
    """
    weights = torch.exp(-gt_sdf.abs() * near_surface_weight)  # [B, P]
    raw_l1 = (pred_sdf - gt_sdf).abs()                         # [B, P]
    weighted = (weights * raw_l1).sum() / (weights.sum() + 1e-8)
    return weighted


def eikonal_loss(
    points: torch.Tensor,
    sdf_values: torch.Tensor,
) -> torch.Tensor:
    """Eikonal regularization: penalize ||∇SDF(x)|| deviating from 1.

    The caller must ensure `points` has `requires_grad=True` so that
    gradients can be computed through the SDF network.

    Args:
        points: [B, P, 3] query points, requires_grad=True.
        sdf_values: [B, P] SDF values output by the network.

    Returns:
        Scalar loss = mean((||∇SDF|| - 1)²).
    """
    assert points.requires_grad, (
        "eikonal_loss requires points.requires_grad=True. "
        "Set points = points.detach().requires_grad_(True) before forward."
    )

    grad_outputs = torch.ones_like(sdf_values)

    gradients = torch.autograd.grad(
        outputs=sdf_values,
        inputs=points,
        grad_outputs=grad_outputs,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]  # [B, P, 3]

    grad_norm = gradients.norm(dim=-1)  # [B, P]
    loss = ((grad_norm - 1.0) ** 2).mean()
    return loss


def normal_loss(
    pred_normals: torch.Tensor,
    gt_normals: torch.Tensor,
    gt_sdf: Optional[torch.Tensor] = None,
    near_surface_threshold: float = 0.05,
) -> torch.Tensor:
    """Normal direction consistency loss for near-surface points.

    Loss = 1 - cos_sim(pred, gt), masked to points close to surface.

    Args:
        pred_normals: [B, P, 3] predicted surface normals (need not be unit).
        gt_normals: [B, P, 3] ground-truth surface normals (unit vectors).
        gt_sdf: Optional [B, P] GT SDF used to mask near-surface points.
                If None, all points are used.
        near_surface_threshold: SDF threshold for near-surface mask.

    Returns:
        Scalar loss.
    """
    cos_sim = F.cosine_similarity(pred_normals, gt_normals, dim=-1)  # [B, P]
    per_point_loss = 1.0 - cos_sim  # [B, P], in [0, 2]

    if gt_sdf is not None:
        near_surface = gt_sdf.abs() < near_surface_threshold  # [B, P] bool
        n_near = near_surface.sum().clamp(min=1)
        loss = (per_point_loss * near_surface.float()).sum() / n_near
    else:
        loss = per_point_loss.mean()

    return loss
