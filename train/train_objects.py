"""Phase 1 Training: Object-level SparseAnchor3D training.

Trains the backbone + anchor generator + SDF decoder on single-object
samples. Uses:
  - accelerate for mixed precision and gradient accumulation
  - W&B logging
  - EMA of model weights
  - 8-bit AdamW from bitsandbytes
  - Cosine LR schedule with linear warmup
  - Gradient clipping

Usage:
    accelerate launch train/train_objects.py --config configs/phase1_objects.yaml
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Accelerate
from accelerate import Accelerator
from accelerate.utils import set_seed

# Config
from omegaconf import DictConfig, OmegaConf

# W&B
try:
    import wandb
    _HAS_WANDB = True
except ImportError:
    _HAS_WANDB = False

# 8-bit AdamW
try:
    import bitsandbytes as bnb
    _HAS_BNB = True
except ImportError:
    _HAS_BNB = False

# Project imports
from sparseanchor.models.scene_model import SparseAnchor3DModel
from sparseanchor.losses.sdf_losses import sdf_loss, normal_loss
from sparseanchor.losses.anchor_losses import total_anchor_loss, silhouette_loss
from sparseanchor.data.dataset import create_object_dataloader
from sparseanchor.geometry.marching_cubes import extract_mesh

# Evaluation imports
sys.path.insert(0, str(Path(__file__).parent))
from eval import chamfer_distance, f_score


# ---------------------------------------------------------------------------
# EMA
# ---------------------------------------------------------------------------

class EMAModel:
    """Exponential moving average of model weights."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {}
        self.backup: Dict[str, torch.Tensor] = {}

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone().float()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                new_avg = (
                    (1.0 - self.decay) * param.data.float()
                    + self.decay * self.shadow[name]
                )
                self.shadow[name].copy_(new_avg)

    def apply_shadow(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name].to(param.dtype))

    def restore(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup.clear()


# ---------------------------------------------------------------------------
# LR Schedule
# ---------------------------------------------------------------------------

def get_lr(
    step: int,
    warmup_steps: int,
    max_steps: int,
    base_lr: float,
    min_lr: float,
) -> float:
    """Cosine decay with linear warmup."""
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine_factor * (base_lr - min_lr)


# ---------------------------------------------------------------------------
# Sample SDF query points
# ---------------------------------------------------------------------------

def sample_query_points(
    surface_pts: torch.Tensor,
    n_near: int = 1024,
    n_free: int = 1024,
    near_sigma: float = 0.01,
) -> torch.Tensor:
    """Sample SDF query points: near-surface and free-space.

    Args:
        surface_pts: [B, M, 3] GT surface points.
        n_near: Number of near-surface samples (perturbed surface pts).
        n_free: Number of free-space samples (uniform in [-1,1]³).
        near_sigma: Std dev of perturbation for near-surface samples.

    Returns:
        [B, n_near+n_free, 3] query points with requires_grad=True.
    """
    B, M, _ = surface_pts.shape
    device = surface_pts.device

    # Near-surface: perturb surface points
    idx = torch.randint(0, M, (B, n_near), device=device)
    near_pts = torch.gather(
        surface_pts, 1,
        idx.unsqueeze(-1).expand(-1, -1, 3)
    )
    near_pts = near_pts + torch.randn_like(near_pts) * near_sigma

    # Free-space: uniform in [-1, 1]³
    free_pts = torch.rand(B, n_free, 3, device=device) * 2.0 - 1.0

    # Combine
    pts = torch.cat([near_pts, free_pts], dim=1)  # [B, n_near+n_free, 3]
    pts = pts.requires_grad_(True)
    return pts


# ---------------------------------------------------------------------------
# Lookup GT SDF at query points
# ---------------------------------------------------------------------------

def sample_gt_sdf(
    sdf_grid: torch.Tensor,
    query_pts: torch.Tensor,
) -> torch.Tensor:
    """Trilinear interpolation of GT SDF grid at query points.

    Args:
        sdf_grid: [B, R, R, R] SDF grid in [-1,1]³.
        query_pts: [B, P, 3] query points in [-1,1]³.

    Returns:
        [B, P] interpolated GT SDF values.
    """
    B, R, _, _ = sdf_grid.shape
    P = query_pts.shape[1]

    # grid_sample expects [B, D, H, W] and grid [B, N, 1, 1, 3]
    grid = sdf_grid.unsqueeze(1)  # [B, 1, R, R, R]
    # query_pts already in [-1,1], rearrange to [B, P, 1, 1, 3]
    pts = query_pts.unsqueeze(2).unsqueeze(2)  # [B, P, 1, 1, 3]
    # grid_sample needs (B, C, D, H, W) and sample (B, D_out, H_out, W_out, 3)
    # Use align_corners=True consistent with [-1,1] range
    sampled = F.grid_sample(
        grid,
        pts,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )  # [B, 1, P, 1, 1]
    return sampled.squeeze(1).squeeze(2).squeeze(2)  # [B, P]


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(
    model: SparseAnchor3DModel,
    dataloader: DataLoader,
    accelerator: Accelerator,
    n_eval_batches: int = 20,
) -> Dict[str, float]:
    """Run evaluation: Chamfer distance and F-score on held-out batches."""
    model.eval()
    all_chamfer: List[float] = []
    all_fscore: List[float] = []

    for batch_idx, batch in enumerate(dataloader):
        if batch_idx >= n_eval_batches:
            break

        image = batch["image"]
        surface_pts = batch["surface_pts"]   # [B, M, 3]
        sdf_grid = batch["sdf"]              # [B, R, R, R]
        bbox = batch["bbox"]                 # [B, 6]

        B = image.shape[0]

        # Forward (object mode: single object slot 0)
        with accelerator.autocast():
            outputs = model(image)

        anchors = outputs["object_anchors"][0]

        # Extract mesh for slot 0
        sdf_grids = model.sdf_decoder.decode_grid(
            anchors["anchor_pos"],
            anchors["anchor_feat"],
            anchors["anchor_scale"],
            resolution=32,  # Lower res for eval speed
        )

        for b in range(B):
            grid_np = sdf_grids[b].cpu().float().numpy()
            verts, faces, _ = extract_mesh(grid_np, spacing=(2/32, 2/32, 2/32))

            if verts.shape[0] < 3:
                all_chamfer.append(1.0)
                all_fscore.append(0.0)
                continue

            # Sample points from predicted mesh
            import trimesh as tri
            pred_mesh = tri.Trimesh(
                vertices=verts.numpy(),
                faces=faces.numpy(),
                process=False,
            )
            pred_pts_np, _ = tri.sample.sample_surface(pred_mesh, 2048)
            pred_pts = torch.from_numpy(pred_pts_np).float()
            gt_pts = surface_pts[b].cpu().float()

            cd = chamfer_distance(pred_pts, gt_pts)
            fs = f_score(pred_pts, gt_pts, threshold=0.01)["f1"]
            all_chamfer.append(cd.item())
            all_fscore.append(fs.item())

    model.train()
    return {
        "chamfer_distance": float(sum(all_chamfer) / max(len(all_chamfer), 1)),
        "f_score": float(sum(all_fscore) / max(len(all_fscore), 1)),
    }


# ---------------------------------------------------------------------------
# Training step
# ---------------------------------------------------------------------------

def compute_loss(
    model: SparseAnchor3DModel,
    batch: Dict[str, torch.Tensor],
    cfg: DictConfig,
    step: int,
) -> Dict[str, torch.Tensor]:
    """Compute combined training loss for one object batch.

    Args:
        model: SparseAnchor3DModel.
        batch: Dict with image, sdf, surface_pts, bbox, mask.
        cfg: Configuration dict.
        step: Current global training step.

    Returns:
        Dict of individual losses plus 'total'.
    """
    image = batch["image"]
    sdf_grid = batch["sdf"]
    surface_pts = batch["surface_pts"]
    bbox = batch["bbox"]

    B = image.shape[0]

    # Sample query points (with grad for eikonal)
    query_pts = sample_query_points(
        surface_pts,
        n_near=1024,
        n_free=1024,
        near_sigma=0.02,
    )

    # requires_grad must survive into the SDF decoder; verify before forward.
    assert query_pts.requires_grad, "query_pts must have requires_grad=True for eikonal/normal losses"

    # Forward pass (object mode: use first slot only)
    outputs = model(image, query_points=query_pts)
    anchors = outputs["object_anchors"][0]   # first object slot

    # SDF values from forward: [B, Q, P] → take slot 0
    pred_sdf_vals = outputs["sdf_values"][:, 0, :]  # [B, P]

    # GT SDF via interpolation
    gt_sdf_vals = sample_gt_sdf(sdf_grid, query_pts.detach())  # [B, P]

    # Losses
    l_sdf = sdf_loss(pred_sdf_vals, gt_sdf_vals)

    # Single gradient computation serves both eikonal and normal losses.
    # pred_sdf_vals already depends on query_pts (requires_grad=True).
    # create_graph=True keeps the grad in the computation graph so both
    # l_eik and l_norm backprop through it. retain_graph defaults to True
    # when create_graph=True, so l_sdf can also backprop through pred_sdf_vals.
    sdf_grad = torch.autograd.grad(
        pred_sdf_vals.sum(), query_pts, create_graph=True
    )[0]  # [B, P, 3]
    assert sdf_grad.requires_grad, "sdf_grad must be in-graph for eikonal/normal losses"

    # Eikonal: (||∇SDF|| - 1)² over all query points
    l_eik = ((sdf_grad.norm(dim=-1) - 1.0) ** 2).mean()

    # Anchor losses
    l_anc = total_anchor_loss(
        anchor_pos=anchors["anchor_pos"],
        anchor_scale=anchors["anchor_scale"],
        gt_surface_pts=surface_pts,
        lambda_coverage=cfg.losses.lambda_coverage,
        lambda_diversity=cfg.losses.lambda_diversity,
    )

    # GT normals: gradient of GT SDF grid (approximated via finite diff)
    with torch.no_grad():
        eps = 2.0 / sdf_grid.shape[-1]
        offsets = torch.eye(3, device=image.device) * eps
        gt_grads = []
        for dim_i in range(3):
            off = offsets[dim_i].reshape(1, 1, 3).expand(B, query_pts.shape[1], 3)
            pts_p = (query_pts.detach() + off).clamp(-1, 1)
            pts_m = (query_pts.detach() - off).clamp(-1, 1)
            sdf_p = sample_gt_sdf(sdf_grid, pts_p)
            sdf_m = sample_gt_sdf(sdf_grid, pts_m)
            gt_grads.append((sdf_p - sdf_m) / (2 * eps))
        gt_normals = torch.stack(gt_grads, dim=-1)  # [B, P, 3]

    # Normal loss: sdf_grad stays in-graph so gradient flows back through the
    # SDF values to decoder weights and anchor parameters. Detaching would zero
    # out all gradient signal from l_norm (the loss would be a constant).
    l_norm = normal_loss(
        pred_normals=sdf_grad,
        gt_normals=gt_normals,
        gt_sdf=gt_sdf_vals,
    )

    # Silhouette loss (only after warmup step)
    l_sil = torch.zeros(1, device=image.device).squeeze()
    if step >= cfg.losses.silhouette_warmup_step and _HAS_WANDB:
        pass  # silhouette requires rendered mesh; skipped in obj-only phase

    # Weighted total
    total = (
        cfg.losses.lambda_sdf * l_sdf
        + cfg.losses.lambda_eikonal * l_eik
        + l_anc
        + cfg.losses.lambda_normal * l_norm
    )

    return {
        "sdf_loss": l_sdf,
        "eikonal_loss": l_eik,
        "anchor_loss": l_anc,
        "normal_loss": l_norm,
        "silhouette_loss": l_sil,
        "total": total,
    }


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 object training.")
    parser.add_argument("--config", type=Path, default="configs/phase1_objects.yaml")
    parser.add_argument("--resume", type=Path, default=None,
                        help="Checkpoint directory to resume from.")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    base_cfg = OmegaConf.load("configs/base.yaml")
    cfg = OmegaConf.merge(base_cfg, cfg)

    # Accelerator
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.training.grad_accum,
        mixed_precision="bf16",
        log_with="wandb" if _HAS_WANDB else None,
    )
    set_seed(42)

    # W&B init
    if _HAS_WANDB and accelerator.is_main_process:
        wandb.init(
            project="SparseAnchor3D",
            name="phase1_objects",
            config=OmegaConf.to_container(cfg, resolve=True),
        )

    # Model
    model = SparseAnchor3DModel(
        n_anchors=cfg.model.n_anchors,
        anchor_dim=cfg.model.anchor_dim,
        feature_dim=cfg.model.feature_dim,
        n_anchor_layers=cfg.model.n_anchor_layers,
        max_scale=cfg.model.max_scale,
        k_neighbors=cfg.model.k_neighbors,
        max_objects=cfg.model.max_objects,
        use_checkpoint=True,
    )

    # EMA
    ema = EMAModel(model, decay=cfg.training.ema_decay)

    # Optimizer: 8-bit AdamW or standard
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if _HAS_BNB:
        optimizer = bnb.optim.AdamW8bit(
            trainable_params,
            lr=cfg.training.lr,
            betas=(0.9, 0.999),
            weight_decay=0.01,
        )
    else:
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=cfg.training.lr,
            betas=(0.9, 0.999),
            weight_decay=0.01,
        )

    # Dataloaders
    train_loader = create_object_dataloader(
        shards_path=cfg.get("data", {}).get("train_shards", "data/train/obj-{000000..000099}.tar"),
        batch_size=cfg.training.batch_size,
        num_workers=cfg.data.num_workers,
        image_size=cfg.data.image_size,
        augment=True,
    )
    val_loader = create_object_dataloader(
        shards_path=cfg.get("data", {}).get("val_shards", "data/val/obj-{000000..000009}.tar"),
        batch_size=cfg.training.batch_size,
        num_workers=cfg.data.num_workers,
        image_size=cfg.data.image_size,
        augment=False,
        shuffle_buffer=0,
    )

    # Prepare with accelerate
    model, optimizer, train_loader, val_loader = accelerator.prepare(
        model, optimizer, train_loader, val_loader
    )

    # Checkpoint dir
    ckpt_dir = Path(cfg.get("training", {}).get("checkpoint_dir", "checkpoints/phase1"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Resume from checkpoint
    start_step = 0
    if args.resume is not None and args.resume.exists():
        accelerator.load_state(str(args.resume))
        # Attempt to read step from checkpoint metadata
        meta_path = args.resume / "meta.pt"
        if meta_path.exists():
            meta = torch.load(meta_path, map_location="cpu")
            start_step = meta.get("step", 0)
        accelerator.print(f"Resumed from step {start_step}")

    # Training loop
    global_step = start_step
    best_chamfer = float("inf")
    train_iter = iter(train_loader)

    model.train()
    accelerator.print(f"Starting training from step {start_step}")

    while global_step < cfg.training.max_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        # LR update
        lr = get_lr(
            step=global_step,
            warmup_steps=cfg.training.warmup_steps,
            max_steps=cfg.training.max_steps,
            base_lr=cfg.training.lr,
            min_lr=cfg.training.min_lr,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # Forward + loss
        with accelerator.accumulate(model):
            losses = compute_loss(
                model=accelerator.unwrap_model(model),
                batch=batch,
                cfg=cfg,
                step=global_step,
            )

            accelerator.backward(losses["total"])

            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), cfg.training.clip_grad)

            optimizer.step()
            optimizer.zero_grad()

        # EMA update
        if accelerator.sync_gradients:
            ema.update(accelerator.unwrap_model(model))

        # Logging
        if global_step % 50 == 0 and accelerator.is_main_process:
            log_dict = {
                "train/total_loss": losses["total"].item(),
                "train/sdf_loss": losses["sdf_loss"].item(),
                "train/eikonal_loss": losses["eikonal_loss"].item(),
                "train/anchor_loss": losses["anchor_loss"].item(),
                "train/normal_loss": losses["normal_loss"].item(),
                "train/lr": lr,
                "step": global_step,
            }
            if _HAS_WANDB:
                wandb.log(log_dict, step=global_step)
            accelerator.print(
                f"Step {global_step:6d} | "
                f"Loss: {losses['total'].item():.4f} | "
                f"SDF: {losses['sdf_loss'].item():.4f} | "
                f"LR: {lr:.6f}"
            )

        # Evaluation
        eval_interval = cfg.get("training", {}).get("eval_interval", 2000)
        if global_step % eval_interval == 0 and global_step > 0:
            ema.apply_shadow(accelerator.unwrap_model(model))
            metrics = evaluate(
                accelerator.unwrap_model(model),
                val_loader,
                accelerator,
            )
            ema.restore(accelerator.unwrap_model(model))

            if accelerator.is_main_process:
                if _HAS_WANDB:
                    wandb.log(
                        {f"val/{k}": v for k, v in metrics.items()},
                        step=global_step,
                    )
                accelerator.print(
                    f"Eval step {global_step}: "
                    + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
                )

                # Save best
                cd = metrics.get("chamfer_distance", float("inf"))
                if cd < best_chamfer:
                    best_chamfer = cd
                    best_path = ckpt_dir / "best"
                    accelerator.save_state(str(best_path))
                    torch.save({"step": global_step, "chamfer": cd},
                               best_path / "meta.pt")
                    accelerator.print(f"New best checkpoint at step {global_step}")

        # Periodic checkpoint save
        save_interval = cfg.get("training", {}).get("save_interval", 5000)
        if global_step % save_interval == 0 and global_step > 0:
            ckpt_path = ckpt_dir / f"step_{global_step:07d}"
            accelerator.save_state(str(ckpt_path))
            torch.save({"step": global_step}, ckpt_path / "meta.pt")

        global_step += 1

    # Final checkpoint
    if accelerator.is_main_process:
        final_path = ckpt_dir / "final"
        accelerator.save_state(str(final_path))
        torch.save({"step": global_step}, final_path / "meta.pt")
        if _HAS_WANDB:
            wandb.finish()
        accelerator.print("Training complete.")


if __name__ == "__main__":
    main()
