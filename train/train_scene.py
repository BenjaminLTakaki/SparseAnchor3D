"""Phase 3 Training: End-to-end scene-level SparseAnchor3D training.

Trains all components jointly on full indoor scene samples.
Loads a Phase 1 checkpoint for warm initialization.

Usage:
    accelerate launch train/train_scene.py --config configs/phase3_scene.yaml \\
        --phase1_ckpt checkpoints/phase1/best
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from accelerate import Accelerator
from accelerate.utils import set_seed
from omegaconf import DictConfig, OmegaConf

try:
    import wandb
    _HAS_WANDB = True
except ImportError:
    _HAS_WANDB = False

try:
    import bitsandbytes as bnb
    _HAS_BNB = True
except ImportError:
    _HAS_BNB = False

from sparseanchor.models.scene_model import SparseAnchor3DModel
from sparseanchor.losses.sdf_losses import sdf_loss, eikonal_loss, normal_loss
from sparseanchor.losses.anchor_losses import total_anchor_loss, silhouette_loss
from sparseanchor.data.dataset import create_scene_dataloader

sys.path.insert(0, str(Path(__file__).parent))
from train_objects import (
    EMAModel,
    get_lr,
    sample_query_points,
    sample_gt_sdf,
)
from eval import evaluate_model


# ---------------------------------------------------------------------------
# Scene-level loss computation
# ---------------------------------------------------------------------------

def build_scene_targets(
    instances: List[List[Dict[str, Any]]],
    n_patches: int,
    device: torch.device,
) -> List[Dict[str, torch.Tensor]]:
    """Convert raw instance metadata to DETR-style targets.

    Args:
        instances: List (B) of instance lists, each instance has
                   {class_id, bbox3d, mask_patch_indices}.
        n_patches: Number of image patches (N).
        device: Target device.

    Returns:
        List of B target dicts with 'labels', 'boxes', 'masks'.
    """
    targets: List[Dict[str, torch.Tensor]] = []
    for inst_list in instances:
        if not inst_list:
            targets.append({
                "labels": torch.zeros(0, dtype=torch.long, device=device),
                "boxes": torch.zeros(0, 6, device=device),
                "masks": torch.zeros(0, n_patches, device=device),
            })
            continue

        labels_list: List[int] = []
        boxes_list: List[List[float]] = []
        masks_list: List[torch.Tensor] = []

        for inst in inst_list:
            labels_list.append(int(inst.get("class_id", 0)))
            bbox = inst.get("bbox3d", [0.0] * 6)
            boxes_list.append(bbox[:6])

            # Build mask over patches
            mask = torch.zeros(n_patches, device=device)
            patch_indices = inst.get("mask_patch_indices", [])
            if patch_indices:
                idx = torch.tensor(patch_indices, dtype=torch.long, device=device)
                idx = idx.clamp(0, n_patches - 1)
                mask[idx] = 1.0
            masks_list.append(mask)

        targets.append({
            "labels": torch.tensor(labels_list, dtype=torch.long, device=device),
            "boxes": torch.tensor(boxes_list, dtype=torch.float32, device=device),
            "masks": torch.stack(masks_list, dim=0),
        })
    return targets


def compute_scene_loss(
    model: SparseAnchor3DModel,
    batch: Dict[str, Any],
    cfg: DictConfig,
    step: int,
) -> Dict[str, torch.Tensor]:
    """Compute combined scene-level training loss.

    Args:
        model: SparseAnchor3DModel.
        batch: Scene batch dict.
        cfg: Config.
        step: Global training step.

    Returns:
        Dict of scalar losses.
    """
    image = batch["image"]              # [B, 3, H, W]
    depth = batch["depth"]              # [B, H, W]
    instances = batch["instances"]      # List[List[Dict]]
    B = image.shape[0]
    device = image.device

    # Forward without SDF query (first pass to get structure)
    outputs = model(image)

    patch_tokens = outputs["patch_tokens"]          # [B, N, 768]
    scene_pred = outputs["scene_pred"]
    N_patches = patch_tokens.shape[1]

    # Scene decomposer loss
    targets = build_scene_targets(instances, N_patches, device)
    decomp_losses = model.scene_decomposer.compute_loss(scene_pred, targets)

    # Per-object SDF losses (aggregate over active slots)
    sdf_losses_total = torch.zeros(1, device=device).squeeze()
    eik_losses_total = torch.zeros(1, device=device).squeeze()
    anc_losses_total = torch.zeros(1, device=device).squeeze()
    n_active_slots = 0

    # Determine which object slots are "active" (not no-object)
    pred_logits = scene_pred["pred_logits"]  # [B, Q, C+1]
    no_obj_idx = model.scene_decomposer.n_classes
    # A slot is active if its predicted class is not no-object
    pred_classes = pred_logits.argmax(dim=-1)  # [B, Q]
    active_mask = pred_classes != no_obj_idx   # [B, Q] bool

    # Build dummy surface pts from depth for anchor coverage
    # Lifted depth points serve as proxy surface pts
    H_img, W_img = image.shape[2], image.shape[3]
    P_h, P_w = H_img // 14, W_img // 14  # patch grid

    # Create approximate intrinsics from FOV
    fov = outputs["camera"]["fov_degrees"]  # [B]
    fx = 1.0 / torch.tan(fov * (math.pi / 180.0) / 2.0)  # [B]
    fx_px = fx * W_img / 2.0
    fy_px = fx * H_img / 2.0
    cx_px = W_img / 2.0
    cy_px = H_img / 2.0

    K = torch.zeros(B, 3, 3, device=device)
    K[:, 0, 0] = fx_px
    K[:, 1, 1] = fy_px
    K[:, 0, 2] = cx_px
    K[:, 1, 2] = cy_px
    K[:, 2, 2] = 1.0

    from sparseanchor.utils.camera import unproject_depth
    surface_pts_proxy = unproject_depth(depth, K)  # [B, H*W, 3]
    # Subsample for efficiency
    n_pts = min(2048, surface_pts_proxy.shape[1])
    idx_pts = torch.randperm(surface_pts_proxy.shape[1], device=device)[:n_pts]
    surface_pts_proxy = surface_pts_proxy[:, idx_pts, :]

    # Normalize to [-1,1]
    pts_max = surface_pts_proxy.abs().max().clamp(min=1e-8)
    surface_pts_proxy = surface_pts_proxy / pts_max

    for q_idx in range(model.max_objects):
        # Skip if not active in any batch element
        if not active_mask[:, q_idx].any():
            continue

        anchors = outputs["object_anchors"][q_idx]

        # Sample query pts
        query_pts = sample_query_points(
            surface_pts_proxy, n_near=512, n_free=512, near_sigma=0.03
        )

        pred_sdf_vals = model.sdf_decoder(
            query_pts,
            anchors["anchor_pos"],
            anchors["anchor_scale"],
            anchors["anchor_feat"],
        )

        # Eikonal
        pts_eik = query_pts
        sdf_eik = model.sdf_decoder(
            pts_eik,
            anchors["anchor_pos"],
            anchors["anchor_scale"],
            anchors["anchor_feat"],
        )
        l_eik = eikonal_loss(pts_eik, sdf_eik)
        eik_losses_total = eik_losses_total + l_eik

        # Anchor losses
        l_anc = total_anchor_loss(
            anchor_pos=anchors["anchor_pos"],
            anchor_scale=anchors["anchor_scale"],
            gt_surface_pts=surface_pts_proxy,
        )
        anc_losses_total = anc_losses_total + l_anc
        n_active_slots += 1

    if n_active_slots > 0:
        eik_losses_total = eik_losses_total / n_active_slots
        anc_losses_total = anc_losses_total / n_active_slots

    # Combine all losses
    total = (
        decomp_losses["total"]
        + cfg.losses.lambda_eikonal * eik_losses_total
        + anc_losses_total
    )

    return {
        "decomp_loss": decomp_losses["total"],
        "cls_loss": decomp_losses["cls_loss"],
        "box_loss": decomp_losses["box_loss"],
        "mask_loss": decomp_losses["mask_loss"],
        "eikonal_loss": eik_losses_total,
        "anchor_loss": anc_losses_total,
        "total": total,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 scene training.")
    parser.add_argument("--config", type=Path, default="configs/phase3_scene.yaml")
    parser.add_argument("--phase1_ckpt", type=Path, default=None,
                        help="Phase 1 checkpoint to warm-initialize from.")
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    cfg = OmegaConf.merge(
        OmegaConf.load("configs/base.yaml"),
        OmegaConf.load(args.config),
    )

    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.training.grad_accum,
        mixed_precision="bf16",
    )
    set_seed(42)

    if _HAS_WANDB and accelerator.is_main_process:
        wandb.init(
            project="SparseAnchor3D",
            name="phase3_scene",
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

    # Load Phase 1 weights
    if args.phase1_ckpt is not None and args.phase1_ckpt.exists():
        accelerator.load_state(str(args.phase1_ckpt))
        accelerator.print(f"Loaded Phase 1 checkpoint from {args.phase1_ckpt}")

    ema = EMAModel(model, decay=cfg.training.ema_decay)

    # Lower LR for fine-tuning
    scene_lr = cfg.training.get("scene_lr", cfg.training.lr * 0.1)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if _HAS_BNB:
        optimizer = bnb.optim.AdamW8bit(
            trainable_params, lr=scene_lr, weight_decay=0.01
        )
    else:
        optimizer = torch.optim.AdamW(
            trainable_params, lr=scene_lr, weight_decay=0.01
        )

    train_loader = create_scene_dataloader(
        shards_path=cfg.get("data", {}).get("train_scene_shards",
                   "data/scene_train/scene-{000000..000099}.tar"),
        batch_size=cfg.training.batch_size,
        num_workers=cfg.data.num_workers,
        image_size=cfg.data.image_size,
        augment=True,
    )

    model, optimizer, train_loader = accelerator.prepare(model, optimizer, train_loader)

    ckpt_dir = Path(cfg.get("training", {}).get("checkpoint_dir", "checkpoints/phase3"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    start_step = 0
    if args.resume is not None and args.resume.exists():
        accelerator.load_state(str(args.resume))
        meta_path = args.resume / "meta.pt"
        if meta_path.exists():
            meta = torch.load(meta_path, map_location="cpu")
            start_step = meta.get("step", 0)

    global_step = start_step
    train_iter = iter(train_loader)
    model.train()

    accelerator.print("Starting Phase 3 scene training...")

    while global_step < cfg.training.max_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        lr = get_lr(
            step=global_step,
            warmup_steps=cfg.training.warmup_steps,
            max_steps=cfg.training.max_steps,
            base_lr=scene_lr,
            min_lr=cfg.training.min_lr,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        with accelerator.accumulate(model):
            losses = compute_scene_loss(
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

        if accelerator.sync_gradients:
            ema.update(accelerator.unwrap_model(model))

        if global_step % 50 == 0 and accelerator.is_main_process:
            log_dict = {
                "train/total_loss": losses["total"].item(),
                "train/decomp_loss": losses["decomp_loss"].item(),
                "train/cls_loss": losses["cls_loss"].item(),
                "train/box_loss": losses["box_loss"].item(),
                "train/anchor_loss": losses["anchor_loss"].item(),
                "train/lr": lr,
                "step": global_step,
            }
            if _HAS_WANDB:
                wandb.log(log_dict, step=global_step)
            accelerator.print(
                f"Step {global_step:6d} | "
                f"Loss: {losses['total'].item():.4f} | "
                f"Decomp: {losses['decomp_loss'].item():.4f} | "
                f"LR: {lr:.6f}"
            )

        save_interval = cfg.get("training", {}).get("save_interval", 5000)
        if global_step % save_interval == 0 and global_step > 0:
            ckpt_path = ckpt_dir / f"step_{global_step:07d}"
            accelerator.save_state(str(ckpt_path))
            torch.save({"step": global_step}, ckpt_path / "meta.pt")

        global_step += 1

    if accelerator.is_main_process:
        final_path = ckpt_dir / "final"
        accelerator.save_state(str(final_path))
        if _HAS_WANDB:
            wandb.finish()
        accelerator.print("Phase 3 training complete.")


if __name__ == "__main__":
    main()
