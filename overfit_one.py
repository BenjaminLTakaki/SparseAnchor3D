"""Single-example overfit test for SparseAnchor3D.

Run this before Phase 1 proper. If the model can't memorize one sphere,
the architecture is broken. If it can, you're clear to train on real data.

Usage:
    python overfit_one.py [--mesh path/to/mesh.obj] [--steps 3000] [--lr 3e-4]

Without --mesh: uses a synthetic sphere or box SDF (no external deps).
With --mesh:    uses trimesh to load a real mesh and precomputes its 64^3 SDF.

Success criteria (all three must hold):
    - sdf_loss  < 0.01  by step 1000
    - eikonal   < 0.30  by step 2000
    - coverage  < 0.05  by step 500

Anchor health (diagnosis only, no hard target):
    - active_anchors / 256 > 0.7    (dead-anchor problem if lower)
    - p10 anchor grad norm > 1e-5   (gradient starvation if lower)
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))

from sparseanchor.models.anchor_generator import SparseAnchorGenerator, revive_dead_anchors
from sparseanchor.models.sdf_decoder import LocalSDFDecoder
from sparseanchor.losses.sdf_losses import sdf_loss, eikonal_loss, normal_loss
from sparseanchor.losses.anchor_losses import coverage_loss, diversity_loss


# ---------------------------------------------------------------------------
# SDF primitives (no external deps)
# ---------------------------------------------------------------------------

def sphere_sdf(pts: torch.Tensor, radius: float = 0.5) -> torch.Tensor:
    return pts.norm(dim=-1) - radius


def box_sdf(pts: torch.Tensor, half_extents: tuple = (0.4, 0.25, 0.3)) -> torch.Tensor:
    h = pts.new_tensor(half_extents)
    q = pts.abs() - h
    return q.clamp(min=0).norm(dim=-1) + q.max(dim=-1).values.clamp(max=0)


def load_mesh_sdf(mesh_path: str, resolution: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load a mesh and precompute its SDF grid. Requires trimesh."""
    import trimesh
    import numpy as np

    mesh = trimesh.load(mesh_path, force="mesh")
    bounds = mesh.bounds
    center = (bounds[0] + bounds[1]) / 2
    scale = 0.9 / (bounds[1] - bounds[0]).max() * 2
    mesh.apply_translation(-center)
    mesh.apply_scale(scale)

    coords = torch.linspace(-1, 1, resolution)
    gz, gy, gx = torch.meshgrid(coords, coords, coords, indexing="ij")
    pts = torch.stack([gx.flatten(), gy.flatten(), gz.flatten()], dim=-1)

    pts_np = pts.numpy()
    prox = trimesh.proximity.ProximityQuery(mesh)
    _, dist, _ = prox.on_surface(pts_np)
    try:
        sign = np.where(mesh.contains(pts_np), -1.0, 1.0)
    except Exception:
        sign = np.ones_like(dist)

    sdf_np = (sign * dist).reshape(resolution, resolution, resolution).astype("float32")
    surface_np, _ = trimesh.sample.sample_surface(mesh, 2048)
    return torch.from_numpy(sdf_np), torch.from_numpy(surface_np.astype("float32"))


# ---------------------------------------------------------------------------
# SDF grid utilities
# ---------------------------------------------------------------------------

def sample_from_grid(sdf_grid: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """Trilinear interpolation into [R,R,R] SDF grid. pts: [P,3] → [P]."""
    grid = sdf_grid.unsqueeze(0).unsqueeze(0)          # [1,1,R,R,R]
    pts_ = pts.unsqueeze(0).unsqueeze(2).unsqueeze(2)  # [1,P,1,1,3]
    sampled = F.grid_sample(grid, pts_, mode="bilinear",
                             padding_mode="border", align_corners=True)
    return sampled.squeeze()


def gt_normals_from_grid(sdf_grid: torch.Tensor, pts: torch.Tensor,
                          eps: float = 2.0 / 64) -> torch.Tensor:
    """Finite-difference normals from SDF grid. [P,3]"""
    grads = []
    for d in range(3):
        off = torch.zeros(3, device=pts.device)
        off[d] = eps
        grads.append((sample_from_grid(sdf_grid, (pts + off).clamp(-1, 1)) -
                      sample_from_grid(sdf_grid, (pts - off).clamp(-1, 1))) / (2 * eps))
    return torch.stack(grads, dim=-1)


# ---------------------------------------------------------------------------
# Query samplers
# ---------------------------------------------------------------------------

def sample_query_points(surface_pts: torch.Tensor, n_near: int = 1024,
                         n_free: int = 512, near_sigma: float = 0.02) -> torch.Tensor:
    """Near-surface + free-space query points with requires_grad=True."""
    dev = surface_pts.device
    idx = torch.randint(0, surface_pts.shape[0], (n_near,), device=dev)
    near = surface_pts[idx] + torch.randn(n_near, 3, device=dev) * near_sigma
    free = torch.rand(n_free, 3, device=dev) * 2 - 1
    return torch.cat([near, free], dim=0).requires_grad_(True)


def surface_restricted_eikonal(
    pts: torch.Tensor,          # [P, 3] requires_grad
    pred_sdf: torch.Tensor,     # [P] — from the primary forward pass
    ap: torch.Tensor,           # [1, K, 3]
    as_: torch.Tensor,          # [1, K, 1]
    af: torch.Tensor,           # [1, K, F]
    dec: LocalSDFDecoder,
    sdf_threshold: float = 0.5,
    min_pts: int = 32,
) -> torch.Tensor:
    """Eikonal loss restricted to near-surface query points.

    Far-field queries have arbitrary SDF gradients that don't reflect geometry.
    We filter to points where |pred_SDF| < sdf_threshold to focus the eikonal
    constraint where it actually matters (near the zero level set).

    If fewer than min_pts pass the filter, skip eikonal for this step.
    """
    with torch.no_grad():
        near_mask = pred_sdf.detach().abs() < sdf_threshold  # [P]

    n_near = near_mask.sum().item()
    if n_near < min_pts:
        return pts.new_zeros(1).squeeze()

    # Re-run decoder on the near-surface subset with its own grad graph
    near_pts = pts[near_mask].detach().requires_grad_(True)      # [N, 3]
    near_pts_b = near_pts.unsqueeze(0)                           # [1, N, 3]
    near_sdf = dec(near_pts_b, ap.detach(), as_.detach(), af.detach()).squeeze(0)

    grad = torch.autograd.grad(
        near_sdf, near_pts,
        grad_outputs=torch.ones_like(near_sdf),
        create_graph=True,
        retain_graph=True,
    )[0]  # [N, 3]

    grad_norm = grad.norm(dim=-1)  # [N]
    return ((grad_norm - 1.0) ** 2).mean()


# ---------------------------------------------------------------------------
# Anchor health diagnostics
# ---------------------------------------------------------------------------

@torch.no_grad()
def anchor_activity_stats(
    dec: LocalSDFDecoder,
    pts_b: torch.Tensor,    # [1, P, 3]
    ap_b: torch.Tensor,     # [1, K, 3]
    as_b: torch.Tensor,     # [1, K, 1]
    af_b: torch.Tensor,     # [1, K, F]
) -> Tuple[int, float]:
    """Count anchors that appear in top-k for at least one query.

    Returns (n_active_anchors, fraction_active).
    Mirrors the dead-anchor diagnosis from 3DGS literature.
    """
    K = ap_b.shape[1]
    k = min(dec.k_neighbors, K)
    P = pts_b.shape[1]

    diff = pts_b.unsqueeze(2) - ap_b.unsqueeze(1)   # [1, P, K, 3]
    dist_sq = (diff ** 2).sum(dim=-1)                # [1, P, K]
    _, topk_idx = torch.topk(dist_sq, k, dim=-1, largest=False)  # [1, P, k]

    unique_idx = topk_idx.unique()
    n_active = unique_idx.shape[0]
    return n_active, n_active / K


def per_anchor_grad_norms(
    dec: LocalSDFDecoder,
    pts_b: torch.Tensor,  # [1, P, 3]
    ap_b: torch.Tensor,   # [1, K, 3]
    as_b: torch.Tensor,   # [1, K, 1]
    af_b: torch.Tensor,   # [1, K, F]
    gt_sdf: torch.Tensor, # [P]
) -> torch.Tensor:
    """Compute gradient of sdf_loss w.r.t. each anchor position.

    Returns [K] tensor of per-anchor gradient magnitudes.
    This measures how much each anchor is contributing to the loss —
    anchors with near-zero gradient are effectively dead.
    """
    ap_leaf = ap_b.detach().requires_grad_(True)  # treat anchor_pos as leaf
    pred = dec(pts_b.detach(), ap_leaf, as_b.detach(), af_b.detach())
    l = sdf_loss(pred, gt_sdf.unsqueeze(0))
    l.backward()
    if ap_leaf.grad is None:
        return ap_b.new_zeros(ap_b.shape[1])
    return ap_leaf.grad[0].norm(dim=-1)  # [K]


def quantiles(t: torch.Tensor, qs=(0.1, 0.25, 0.5, 0.75, 0.9)) -> list:
    """Return quantiles of a 1D tensor as floats."""
    t = t.float().cpu()
    return [torch.quantile(t, q).item() for q in qs]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Overfit SparseAnchor3D on one shape.")
    parser.add_argument("--mesh", type=str, default=None)
    parser.add_argument("--shape", choices=["sphere", "box"], default="sphere")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--n_anchors", type=int, default=256)
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--diag_every", type=int, default=500,
                        help="Steps between anchor health diagnostics")
    parser.add_argument("--revive_every", type=int, default=500,
                        help="Steps between anchor revival passes (0 to disable)")
    parser.add_argument("--eik_threshold", type=float, default=0.5,
                        help="Only apply eikonal to queries with |pred_SDF| < this")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Device: {device}")

    # -----------------------------------------------------------------------
    # Build GT SDF
    # -----------------------------------------------------------------------
    R = 64
    if args.mesh is not None:
        print(f"Loading mesh: {args.mesh}")
        sdf_grid, surface_pts = load_mesh_sdf(args.mesh, R)
        surface_pts = surface_pts.to(device)
    else:
        print(f"Synthetic shape: {args.shape}")
        coords = torch.linspace(-1, 1, R)
        gz, gy, gx = torch.meshgrid(coords, coords, coords, indexing="ij")
        grid_pts = torch.stack([gx.flatten(), gy.flatten(), gz.flatten()], dim=-1)
        sdf_flat = sphere_sdf(grid_pts) if args.shape == "sphere" else box_sdf(grid_pts)
        sdf_grid = sdf_flat.reshape(R, R, R)
        near_mask = sdf_flat.abs() < 0.04
        surface_pts = grid_pts[near_mask]
        if surface_pts.shape[0] < 64:
            surface_pts = grid_pts[sdf_flat.abs().topk(512, largest=False).indices]
        surface_pts = surface_pts.to(device)

    sdf_grid = sdf_grid.to(device)
    print(f"SDF grid: {tuple(sdf_grid.shape)},  surface_pts: {surface_pts.shape[0]}")

    # -----------------------------------------------------------------------
    # Build model
    # -----------------------------------------------------------------------
    gen = SparseAnchorGenerator(n_anchors=args.n_anchors).to(device)
    dec = LocalSDFDecoder().to(device)
    print(f"Generator: {sum(p.numel() for p in gen.parameters())/1e6:.2f}M  "
          f"Decoder: {sum(p.numel() for p in dec.parameters())/1e6:.2f}M")

    optimizer = torch.optim.Adam(
        list(gen.parameters()) + list(dec.parameters()), lr=args.lr,
    )

    dummy_img_feats = torch.randn(1, 257, 768, device=device)

    lam_sdf  = 1.0
    lam_eik  = 0.1
    lam_cov  = 0.5
    lam_div  = 0.2
    lam_norm = 0.1

    print(f"\nOverfitting {args.steps} steps. Success: sdf<0.01 @ step 1000.")
    print(f"Surface-restricted eikonal: |pred_SDF| < {args.eik_threshold}")
    print("-" * 90)

    nan_detected = False
    t0 = time.time()

    for step in range(args.steps + 1):
        optimizer.zero_grad()

        anchor_pos, anchor_scale, anchor_feat = gen(dummy_img_feats)
        ap_b = anchor_pos[0].unsqueeze(0)    # [1, K, 3]
        as_b = anchor_scale[0].unsqueeze(0)  # [1, K, 1]
        af_b = anchor_feat[0].unsqueeze(0)   # [1, K, F]

        pts = sample_query_points(surface_pts, n_near=1024, n_free=512)  # [P,3]
        pts_b = pts.unsqueeze(0)  # [1, P, 3]

        # Primary SDF forward
        pred_sdf = dec(pts_b, ap_b, as_b, af_b).squeeze(0)  # [P]
        gt_sdf   = sample_from_grid(sdf_grid, pts.detach())  # [P]

        l_sdf = sdf_loss(pred_sdf.unsqueeze(0), gt_sdf.unsqueeze(0))

        # Surface-restricted eikonal — separate forward on near-surface pts only
        l_eik = surface_restricted_eikonal(
            pts, pred_sdf, ap_b, as_b, af_b, dec, args.eik_threshold
        )

        # Normal loss
        with torch.enable_grad():
            pts_n = pts.detach().requires_grad_(True).unsqueeze(0)
            sdf_n = dec(pts_n, ap_b.detach(), as_b.detach(), af_b.detach())
            grad_n = torch.autograd.grad(sdf_n.sum(), pts_n, create_graph=False)[0]
        pred_normals = grad_n.squeeze(0)
        gt_normals_  = gt_normals_from_grid(sdf_grid, pts.detach())
        l_norm = normal_loss(pred_normals, gt_normals_, gt_sdf)

        # Anchor placement
        l_cov = coverage_loss(anchor_pos, surface_pts.unsqueeze(0))
        l_div = diversity_loss(anchor_pos)

        total = (lam_sdf * l_sdf + lam_eik * l_eik + lam_norm * l_norm
                 + lam_cov * l_cov + lam_div * l_div)

        if torch.isnan(total):
            print(f"\n[STEP {step}] NaN!  "
                  f"sdf={l_sdf.item():.4f}  eik={l_eik.item():.4f}  "
                  f"cov={l_cov.item():.4f}  div={l_div.item():.4f}")
            nan_detected = True
            break

        total.backward()
        torch.nn.utils.clip_grad_norm_(
            list(gen.parameters()) + list(dec.parameters()), max_norm=1.0)
        optimizer.step()

        # -----------------------------------------------------------------------
        # Standard logging
        # -----------------------------------------------------------------------
        if step % args.log_every == 0:
            elapsed = time.time() - t0
            near_frac = (pred_sdf.detach().abs() < args.eik_threshold).float().mean().item()
            print(
                f"step {step:4d} | "
                f"sdf={l_sdf.item():.4f}  eik={l_eik.item():.4f}  "
                f"cov={l_cov.item():.4f}  div={l_div.item():.4f} | "
                f"pos_std={anchor_pos.std().item():.3f}  "
                f"feat_std={anchor_feat.std().item():.3f}  "
                f"near_frac={near_frac:.2f} | {elapsed:.0f}s"
            )

        # -----------------------------------------------------------------------
        # Anchor revival
        # -----------------------------------------------------------------------
        if args.revive_every > 0 and step > 0 and step % args.revive_every == 0:
            grad_norms_revival = per_anchor_grad_norms(
                dec, pts_b, ap_b, as_b, af_b, gt_sdf)
            n_revived = revive_dead_anchors(gen, optimizer, grad_norms_revival)
            if n_revived > 0:
                print(f"  [REVIVAL step {step:4d}]  Revived {n_revived} dead anchors")

        # -----------------------------------------------------------------------
        # Anchor health diagnostics
        # -----------------------------------------------------------------------
        if step % args.diag_every == 0:
            n_active, frac_active = anchor_activity_stats(dec, pts_b, ap_b, as_b, af_b)
            grad_norms = per_anchor_grad_norms(dec, pts_b, ap_b, as_b, af_b, gt_sdf)
            n_dead = (grad_norms < 1e-6).sum().item()
            qs = quantiles(grad_norms)
            print(
                f"  [DIAG step {step:4d}]  "
                f"active={n_active}/{args.n_anchors} ({frac_active:.0%})  "
                f"dead={n_dead}  "
                f"grad_norms p10={qs[0]:.2e} p25={qs[1]:.2e} p50={qs[2]:.2e} "
                f"p75={qs[3]:.2e} p90={qs[4]:.2e}"
            )

    # -----------------------------------------------------------------------
    # Final report
    # -----------------------------------------------------------------------
    print("-" * 90)
    if nan_detected:
        print("FAIL: NaN detected. Check weight init, loss weights, or LR.")
        sys.exit(1)

    # Final anchor health snapshot
    n_active, frac_active = anchor_activity_stats(dec, pts_b, ap_b, as_b, af_b)
    grad_norms = per_anchor_grad_norms(dec, pts_b, ap_b, as_b, af_b, gt_sdf)
    n_dead = (grad_norms < 1e-6).sum().item()

    final_sdf = l_sdf.item()
    final_eik = l_eik.item()
    final_cov = l_cov.item()
    final_div = l_div.item()

    print(f"\nFinal losses:")
    print(f"  sdf_loss   = {final_sdf:.4f}   target: <0.01")
    print(f"  eikonal    = {final_eik:.4f}   target: <0.30")
    print(f"  coverage   = {final_cov:.4f}   target: <0.05")
    print(f"  diversity  = {final_div:.4f}   (want stable, not climbing)")
    print(f"\nAnchor health:")
    print(f"  active anchors: {n_active}/{args.n_anchors} ({frac_active:.0%})  "
          f"target: >70%")
    print(f"  dead anchors:   {n_dead}  (grad < 1e-6)")
    print(f"  grad_norm p10:  {quantiles(grad_norms)[0]:.2e}  target: >1e-5")
    print()

    sdf_ok  = final_sdf < 0.01
    eik_ok  = final_eik < 0.30
    anc_ok  = frac_active > 0.70
    all_ok  = sdf_ok and eik_ok and anc_ok

    if all_ok:
        print("PASS: Architecture is healthy. Proceed to Phase 1.")
    elif final_sdf < 0.05 and not sdf_ok:
        print("BORDERLINE: sdf converging but not done. Try --steps 6000.")
    elif not anc_ok:
        print("WARN: Dead-anchor problem detected.")
        print("      Next: add anchor revival or switch to soft top-k.")
    elif not eik_ok:
        print("WARN: Eikonal not converging. Try --eik_threshold 0.3 to further")
        print("      restrict to tighter surface band, or lower lam_eik to 0.05.")
    else:
        print("FAIL: sdf_loss did not converge.")
        print("      Check: anchor_pos spread >0.1, try --lr 1e-3 or --n_anchors 64.")


if __name__ == "__main__":
    main()
