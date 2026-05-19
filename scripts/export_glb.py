"""CLI: Run inference on an image and export reconstructed scene as GLB.

Usage:
    python scripts/export_glb.py \\
        --image /path/to/image.jpg \\
        --checkpoint checkpoints/phase3/best \\
        --output /path/to/output.glb \\
        --resolution 64 \\
        --config configs/phase3_scene.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from omegaconf import OmegaConf

from sparseanchor.models.scene_model import SparseAnchor3DModel
from sparseanchor.geometry.marching_cubes import extract_mesh
from sparseanchor.utils.mesh_io import export_scene_glb, normalize_mesh


# ---------------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------------

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def preprocess_image(
    image_path: Path,
    image_size: int = 512,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Load and preprocess an image for inference.

    Args:
        image_path: Path to input image.
        image_size: Spatial resolution (must be divisible by 14).
        device: Target device.

    Returns:
        [1, 3, H, W] normalized image tensor.
    """
    # Ensure divisible by patch size 14
    image_size = (image_size // 14) * 14

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)
    return tensor


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_inference(
    model: SparseAnchor3DModel,
    image: torch.Tensor,
    sdf_resolution: int = 64,
    score_threshold: float = 0.3,
    device: torch.device = torch.device("cpu"),
) -> List[Tuple[torch.Tensor, torch.Tensor, str, torch.Tensor]]:
    """Run full inference pipeline and extract per-object meshes.

    Args:
        model: Loaded SparseAnchor3DModel.
        image: [1, 3, H, W] preprocessed image.
        sdf_resolution: SDF grid resolution for marching cubes.
        score_threshold: Minimum class probability to include an object slot.
        device: Compute device.

    Returns:
        List of (verts, faces, name, transform_4x4) for each active object slot.
    """
    model.eval()
    outputs = model(image)

    scene_pred = outputs["scene_pred"]
    pred_logits = scene_pred["pred_logits"]   # [1, Q, C+1]
    pred_boxes = scene_pred["pred_boxes"]     # [1, Q, 6]

    # Determine active slots
    no_obj_idx = model.scene_decomposer.n_classes
    probs = pred_logits[0].softmax(dim=-1)    # [Q, C+1]
    # Max class prob excluding no-object
    max_class_prob = probs[:, :no_obj_idx].max(dim=-1).values  # [Q]
    active_slots = (max_class_prob > score_threshold).nonzero(as_tuple=True)[0]

    results: List[Tuple[torch.Tensor, torch.Tensor, str, torch.Tensor]] = []
    spacing = (2.0 / sdf_resolution,) * 3

    for q_idx in active_slots.tolist():
        anchors = outputs["object_anchors"][q_idx]

        # Decode SDF grid
        sdf_grid = model.sdf_decoder.decode_grid(
            anchors["anchor_pos"],
            anchors["anchor_feat"],
            anchors["anchor_scale"],
            resolution=sdf_resolution,
        )  # [1, R, R, R]

        grid_np = sdf_grid[0].cpu().float().numpy()
        verts, faces, _ = extract_mesh(grid_np, spacing=spacing)

        if verts.shape[0] < 3:
            continue

        # Normalize mesh to unit cube
        verts, faces = normalize_mesh(verts, faces)

        # Build object-to-world transform from predicted 3D box
        box = pred_boxes[0, q_idx].cpu()  # [6]: cx, cy, cz, sx, sy, sz
        center = box[:3]   # [3]
        size = box[3:]     # [3]

        # 4x4 transform: scale by size, translate to center
        transform = torch.eye(4)
        transform[0, 0] = size[0].item()
        transform[1, 1] = size[1].item()
        transform[2, 2] = size[2].item()
        transform[:3, 3] = center

        # Object name from class prediction
        pred_class = probs[q_idx, :no_obj_idx].argmax().item()
        name = f"object_{q_idx:03d}_class{pred_class}"

        results.append((verts, faces, name, transform))

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inference: single image → 3D scene GLB export."
    )
    parser.add_argument("--image", type=Path, required=True,
                        help="Input RGB image path.")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Accelerate checkpoint directory.")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output .glb file path.")
    parser.add_argument("--config", type=Path,
                        default=Path("configs/phase3_scene.yaml"),
                        help="Model configuration YAML.")
    parser.add_argument("--resolution", type=int, default=64,
                        help="SDF grid resolution for marching cubes.")
    parser.add_argument("--image_size", type=int, default=512,
                        help="Input image size.")
    parser.add_argument("--score_threshold", type=float, default=0.3,
                        help="Object detection score threshold.")
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)

    # Load config
    base_cfg = OmegaConf.load("configs/base.yaml")
    model_cfg = OmegaConf.load(args.config) if args.config.exists() else OmegaConf.create({})
    cfg = OmegaConf.merge(base_cfg, model_cfg)

    print(f"Loading model from {args.checkpoint}...")
    model = SparseAnchor3DModel(
        n_anchors=cfg.model.n_anchors,
        anchor_dim=cfg.model.anchor_dim,
        feature_dim=cfg.model.feature_dim,
        n_anchor_layers=cfg.model.n_anchor_layers,
        max_scale=cfg.model.max_scale,
        k_neighbors=cfg.model.k_neighbors,
        max_objects=cfg.model.max_objects,
        use_checkpoint=False,  # No gradient needed for inference
    )

    # Load checkpoint weights
    ckpt_path = args.checkpoint
    if (ckpt_path / "pytorch_model.bin").exists():
        state = torch.load(ckpt_path / "pytorch_model.bin", map_location="cpu")
        model.load_state_dict(state, strict=False)
    elif (ckpt_path / "model.safetensors").exists():
        try:
            from safetensors.torch import load_file
            state = load_file(str(ckpt_path / "model.safetensors"))
            model.load_state_dict(state, strict=False)
        except ImportError:
            print("[WARN] safetensors not installed, trying torch.load...")
            state = torch.load(ckpt_path / "model.safetensors", map_location="cpu")
            model.load_state_dict(state, strict=False)
    else:
        print(f"[WARN] No model weights found in {ckpt_path}. Using random init.")

    model = model.to(device)
    model.eval()

    # Preprocess image
    print(f"Processing image: {args.image}")
    image = preprocess_image(args.image, image_size=args.image_size, device=device)

    # Run inference
    print("Running inference...")
    with torch.no_grad():
        object_meshes = run_inference(
            model=model,
            image=image,
            sdf_resolution=args.resolution,
            score_threshold=args.score_threshold,
            device=device,
        )

    if not object_meshes:
        print("[WARN] No objects detected above score threshold. "
              "Try lowering --score_threshold.")
        # Export empty scene
        object_meshes = []

    print(f"Detected {len(object_meshes)} objects.")

    # Extract components for GLB export
    meshes_for_export = [(v, f, n) for v, f, n, _ in object_meshes]
    transforms_for_export = [t for _, _, _, t in object_meshes]

    if not meshes_for_export:
        # Write empty GLB
        import trimesh
        empty_scene = trimesh.Scene()
        glb_bytes = empty_scene.export(file_type="glb")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "wb") as f:
            f.write(glb_bytes)
        print(f"Exported empty scene to {args.output}")
        return

    # Export GLB
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export_scene_glb(
        object_meshes=meshes_for_export,
        transforms=transforms_for_export,
        output_path=args.output,
    )

    print(f"Successfully exported {len(object_meshes)}-object scene to {args.output}")

    # Print per-object stats
    for verts, faces, name, transform in object_meshes:
        print(f"  {name}: {verts.shape[0]} verts, {faces.shape[0]} faces")


if __name__ == "__main__":
    main()
