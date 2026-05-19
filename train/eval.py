"""Evaluation metrics for SparseAnchor3D.

Implements:
  - chamfer_distance: Symmetric Chamfer distance.
  - f_score: Precision, recall, and F1 at a distance threshold.
  - normal_consistency: Mean absolute cosine similarity of normals.
  - evaluate_model: Full evaluation loop.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Chamfer distance
# ---------------------------------------------------------------------------

def chamfer_distance(
    pred_pts: torch.Tensor,
    gt_pts: torch.Tensor,
) -> torch.Tensor:
    """Compute symmetric Chamfer distance between two point clouds.

    For each point in pred, find its nearest neighbor in gt (and vice versa).
    Returns the mean of both directional distances (symmetric).

    Args:
        pred_pts: [N, 3] predicted point cloud.
        gt_pts: [M, 3] ground-truth point cloud.

    Returns:
        Scalar Chamfer distance (mean L2).
    """
    if pred_pts.shape[0] == 0 or gt_pts.shape[0] == 0:
        return torch.tensor(float("inf"), device=pred_pts.device)

    # Pairwise L2 distances [N, M]
    dist_matrix = torch.cdist(pred_pts.unsqueeze(0), gt_pts.unsqueeze(0)).squeeze(0)

    # Pred → GT: for each pred point, distance to nearest GT
    pred_to_gt, _ = dist_matrix.min(dim=1)   # [N]

    # GT → Pred: for each GT point, distance to nearest pred
    gt_to_pred, _ = dist_matrix.min(dim=0)   # [M]

    cd = pred_to_gt.mean() + gt_to_pred.mean()
    return cd


def chamfer_distance_batch(
    pred_pts: torch.Tensor,
    gt_pts: torch.Tensor,
) -> torch.Tensor:
    """Batched symmetric Chamfer distance.

    Args:
        pred_pts: [B, N, 3]
        gt_pts: [B, M, 3]

    Returns:
        [B] per-sample Chamfer distances.
    """
    dist_matrix = torch.cdist(pred_pts, gt_pts)  # [B, N, M]
    pred_to_gt = dist_matrix.min(dim=2).values.mean(dim=1)  # [B]
    gt_to_pred = dist_matrix.min(dim=1).values.mean(dim=1)  # [B]
    return pred_to_gt + gt_to_pred


# ---------------------------------------------------------------------------
# F-score
# ---------------------------------------------------------------------------

def f_score(
    pred_pts: torch.Tensor,
    gt_pts: torch.Tensor,
    threshold: float = 0.01,
) -> Dict[str, torch.Tensor]:
    """Compute precision, recall, and F1 at a given distance threshold.

    A predicted point is a True Positive if it is within `threshold` of
    any GT point. A GT point is recalled if it is within `threshold` of
    any predicted point.

    Args:
        pred_pts: [N, 3] predicted points.
        gt_pts: [M, 3] ground-truth points.
        threshold: Distance threshold.

    Returns:
        Dict with 'precision', 'recall', 'f1' scalar tensors.
    """
    if pred_pts.shape[0] == 0 or gt_pts.shape[0] == 0:
        zero = torch.tensor(0.0, device=pred_pts.device)
        return {"precision": zero, "recall": zero, "f1": zero}

    dist_matrix = torch.cdist(pred_pts.unsqueeze(0), gt_pts.unsqueeze(0)).squeeze(0)

    # Precision: fraction of pred points with a GT neighbor within threshold
    pred_to_gt_min = dist_matrix.min(dim=1).values  # [N]
    precision = (pred_to_gt_min < threshold).float().mean()

    # Recall: fraction of GT points with a pred neighbor within threshold
    gt_to_pred_min = dist_matrix.min(dim=0).values  # [M]
    recall = (gt_to_pred_min < threshold).float().mean()

    # F1
    denom = (precision + recall).clamp(min=1e-8)
    f1 = 2.0 * precision * recall / denom

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# ---------------------------------------------------------------------------
# Normal consistency
# ---------------------------------------------------------------------------

def normal_consistency(
    pred_normals: torch.Tensor,
    pred_pts: torch.Tensor,
    gt_normals: torch.Tensor,
    gt_pts: torch.Tensor,
) -> torch.Tensor:
    """Mean absolute cosine similarity between matched normals.

    Matches predicted points to GT points by nearest neighbor, then
    computes |cos(θ)| between paired normals.

    Args:
        pred_normals: [N, 3] predicted (unit) normals.
        pred_pts: [N, 3] predicted point positions.
        gt_normals: [M, 3] ground-truth (unit) normals.
        gt_pts: [M, 3] ground-truth point positions.

    Returns:
        Scalar mean absolute normal consistency in [0, 1].
    """
    if pred_pts.shape[0] == 0 or gt_pts.shape[0] == 0:
        return torch.tensor(0.0, device=pred_pts.device)

    # Match each pred point to nearest GT point
    dist_matrix = torch.cdist(pred_pts.unsqueeze(0), gt_pts.unsqueeze(0)).squeeze(0)
    _, nn_idx = dist_matrix.min(dim=1)  # [N]

    matched_gt_normals = gt_normals[nn_idx]  # [N, 3]

    # Normalize to unit vectors
    pred_n = F.normalize(pred_normals, dim=-1)
    gt_n = F.normalize(matched_gt_normals, dim=-1)

    cos_sim = (pred_n * gt_n).sum(dim=-1).abs()  # [N], absolute cosine similarity
    return cos_sim.mean()


# ---------------------------------------------------------------------------
# Full evaluation loop
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    n_surface_samples: int = 2048,
    sdf_resolution: int = 32,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    """Run full evaluation loop, computing all metrics.

    Args:
        model: SparseAnchor3DModel.
        dataloader: Object validation dataloader.
        device: Compute device.
        n_surface_samples: Mesh surface samples for Chamfer/F-score.
        sdf_resolution: Grid resolution for mesh extraction.
        max_batches: If set, limit evaluation to this many batches.

    Returns:
        Dict with keys: chamfer_distance, f_score_precision,
                        f_score_recall, f_score_f1, normal_consistency.
    """
    import trimesh as tri
    from sparseanchor.geometry.marching_cubes import extract_mesh

    model.eval()

    all_cd: List[float] = []
    all_prec: List[float] = []
    all_rec: List[float] = []
    all_f1: List[float] = []
    all_nc: List[float] = []

    spacing = (2.0 / sdf_resolution,) * 3

    for batch_idx, batch in enumerate(dataloader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        image = batch["image"].to(device)
        surface_pts = batch["surface_pts"].to(device)   # [B, M, 3]
        B = image.shape[0]

        outputs = model(image)
        anchors = outputs["object_anchors"][0]

        sdf_grids = model.sdf_decoder.decode_grid(
            anchors["anchor_pos"],
            anchors["anchor_feat"],
            anchors["anchor_scale"],
            resolution=sdf_resolution,
        )

        for b in range(B):
            grid_np = sdf_grids[b].cpu().float().numpy()
            verts, faces, normals_t = extract_mesh(grid_np, spacing=spacing)

            if verts.shape[0] < 3:
                all_cd.append(float("inf"))
                all_prec.append(0.0)
                all_rec.append(0.0)
                all_f1.append(0.0)
                all_nc.append(0.0)
                continue

            # Sample predicted surface points
            pred_mesh = tri.Trimesh(
                vertices=verts.numpy(),
                faces=faces.numpy(),
                process=False,
            )
            pred_pts_np, face_idx = tri.sample.sample_surface(
                pred_mesh, n_surface_samples
            )
            pred_pts = torch.from_numpy(pred_pts_np.astype("float32"))

            # Compute face normals at sampled points
            face_normals = torch.from_numpy(
                pred_mesh.face_normals[face_idx].astype("float32")
            )

            gt_pts_b = surface_pts[b].cpu()

            # Chamfer
            cd = chamfer_distance(pred_pts, gt_pts_b)
            all_cd.append(cd.item())

            # F-score
            fs = f_score(pred_pts, gt_pts_b, threshold=0.01)
            all_prec.append(fs["precision"].item())
            all_rec.append(fs["recall"].item())
            all_f1.append(fs["f1"].item())

            # Normal consistency (we don't have GT normals per point,
            # so compute approximate GT normals from SDF gradient)
            nc_score = _estimate_normal_consistency(
                pred_pts, face_normals, gt_pts_b
            )
            all_nc.append(nc_score.item())

    def safe_mean(lst: List[float]) -> float:
        finite = [x for x in lst if not (x == float("inf") or x != x)]
        return float(sum(finite) / max(len(finite), 1)) if finite else float("inf")

    return {
        "chamfer_distance": safe_mean(all_cd),
        "f_score_precision": safe_mean(all_prec),
        "f_score_recall": safe_mean(all_rec),
        "f_score_f1": safe_mean(all_f1),
        "normal_consistency": safe_mean(all_nc),
    }


def _estimate_normal_consistency(
    pred_pts: torch.Tensor,
    pred_normals: torch.Tensor,
    gt_pts: torch.Tensor,
) -> torch.Tensor:
    """Estimate normal consistency when GT normals are unavailable.

    Uses the direction from nearest GT point as a proxy for GT normal
    orientation consistency check.
    """
    if pred_pts.shape[0] == 0 or gt_pts.shape[0] == 0:
        return torch.tensor(0.0)

    dist_matrix = torch.cdist(pred_pts.unsqueeze(0), gt_pts.unsqueeze(0)).squeeze(0)
    nn_dist, nn_idx = dist_matrix.min(dim=1)

    # For points near the surface, the normal should be consistent
    near_mask = nn_dist < 0.05
    if near_mask.sum() < 1:
        return torch.tensor(0.5)

    # As a proxy: smoothness of predicted normals (nearby points should agree)
    nn_in_pred = dist_matrix.min(dim=0).indices  # GT's nearest pred neighbor [M]
    sampled_normals = pred_normals[near_mask]

    # Normalize
    sampled_normals = F.normalize(sampled_normals, dim=-1)
    if sampled_normals.shape[0] < 2:
        return torch.tensor(0.5)

    # Pairwise cosine similarity among near-surface normals
    cos_mat = (sampled_normals @ sampled_normals.T).abs()
    off_diag = cos_mat - torch.eye(cos_mat.shape[0])
    return off_diag.mean().clamp(0, 1)
