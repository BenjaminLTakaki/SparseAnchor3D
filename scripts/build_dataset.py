"""CLI: Convert rendered 3D-FRONT scenes to WebDataset shards.

Reads render outputs (rgb.png, depth.npy, masks/, boxes.json),
runs SDF precomputation on per-object meshes, assembles samples,
and writes as .tar shards (1000 samples each).

Usage:
    python scripts/build_dataset.py \\
        --render_dir /path/to/renders \\
        --furniture_dir /path/to/3D-FUTURE-model \\
        --output_dir /path/to/shards \\
        --shard_size 1000 \\
        --split train
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import traceback
import warnings
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm
import webdataset as wds

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sparseanchor.data.precompute_sdf import (
    process_mesh,
    normalize_mesh_to_unit_cube,
    compute_sdf_grid,
)


# ---------------------------------------------------------------------------
# Sample collection helpers
# ---------------------------------------------------------------------------

def load_render_view(view_dir: Path) -> Optional[Dict[str, Any]]:
    """Load a single rendered view from disk.

    Args:
        view_dir: Path to view directory containing rgb.png, depth.npy, etc.

    Returns:
        Dict with view data or None if loading fails.
    """
    try:
        rgb_path = view_dir / "rgb.png"
        depth_path = view_dir / "depth.npy"
        boxes_path = view_dir / "boxes.json"

        if not rgb_path.exists() or not depth_path.exists():
            return None

        # Load RGB
        rgb_img = Image.open(rgb_path).convert("RGB")
        rgb_bytes = io.BytesIO()
        rgb_img.save(rgb_bytes, format="PNG")
        rgb_bytes = rgb_bytes.getvalue()

        # Load depth
        depth = np.load(str(depth_path))

        # Load boxes
        boxes: Dict[str, Any] = {}
        if boxes_path.exists():
            with open(boxes_path) as f:
                boxes = json.load(f)

        # Load instance masks
        mask_dir = view_dir / "masks"
        masks: Dict[str, bytes] = {}
        if mask_dir.exists():
            for mask_path in mask_dir.glob("*.png"):
                obj_id = mask_path.stem
                mask_img = Image.open(mask_path).convert("L")
                buf = io.BytesIO()
                mask_img.save(buf, format="PNG")
                masks[obj_id] = buf.getvalue()

        return {
            "rgb_bytes": rgb_bytes,
            "depth": depth,
            "boxes": boxes,
            "masks": masks,
        }
    except Exception as e:
        warnings.warn(f"Failed to load view {view_dir}: {e}", RuntimeWarning)
        return None


def find_furniture_mesh(
    obj_id: str,
    furniture_dir: Path,
) -> Optional[Path]:
    """Find the raw mesh file for a furniture object.

    Args:
        obj_id: Object/model ID.
        furniture_dir: Root of 3D-FUTURE-model directory.

    Returns:
        Path to mesh file or None.
    """
    # Try direct path
    direct = furniture_dir / obj_id / "raw_model.obj"
    if direct.exists():
        return direct

    # Search recursively
    for candidate in furniture_dir.rglob(f"{obj_id}/raw_model.obj"):
        return candidate

    return None


def compute_per_object_sdf(
    obj_id: str,
    furniture_dir: Path,
    sdf_cache_dir: Path,
    resolution: int = 64,
    n_surface_pts: int = 2048,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Compute or load cached SDF for an object.

    Args:
        obj_id: Object model ID.
        furniture_dir: 3D-FUTURE-model root.
        sdf_cache_dir: Cache directory for precomputed SDFs.
        resolution: SDF grid resolution.
        n_surface_pts: Surface point sample count.

    Returns:
        Tuple of (sdf_grid float16 [R,R,R], surface_pts float32 [N,3])
        or None on failure.
    """
    import trimesh

    # Cache paths
    cache_sdf = sdf_cache_dir / obj_id / f"sdf_{resolution}.npy"
    cache_pts = sdf_cache_dir / obj_id / "surface_pts.npy"

    # Load from cache if available
    if cache_sdf.exists() and cache_pts.exists():
        sdf = np.load(str(cache_sdf))
        pts = np.load(str(cache_pts))
        return sdf, pts

    # Find mesh
    mesh_path = find_furniture_mesh(obj_id, furniture_dir)
    if mesh_path is None:
        return None

    # Compute and cache
    ok = process_mesh(
        mesh_path=mesh_path,
        output_dir=sdf_cache_dir,
        resolution=resolution,
        n_surface_pts=n_surface_pts,
    )
    if not ok:
        return None

    if cache_sdf.exists() and cache_pts.exists():
        sdf = np.load(str(cache_sdf))
        pts = np.load(str(cache_pts))
        return sdf, pts

    return None


# ---------------------------------------------------------------------------
# Scene sample generator
# ---------------------------------------------------------------------------

def iter_scene_samples(
    render_dir: Path,
    furniture_dir: Path,
    sdf_cache_dir: Path,
    sdf_resolution: int = 64,
    n_surface_pts: int = 2048,
) -> Generator[Tuple[str, Dict[str, Any]], None, None]:
    """Iterate over all scene/view samples as (key, sample_dict) pairs.

    Each scene contributes N_views samples. Each sample is a full scene view.

    Args:
        render_dir: Root render directory.
        furniture_dir: 3D-FUTURE-model directory.
        sdf_cache_dir: SDF cache directory.
        sdf_resolution: SDF grid resolution.
        n_surface_pts: Surface point sample count.

    Yields:
        (sample_key, sample_dict) where sample_dict has webdataset-compatible
        keys (e.g., 'rgb.png', 'depth.npy', 'instances.json').
    """
    scene_dirs = sorted(p for p in render_dir.iterdir() if p.is_dir())

    for scene_dir in scene_dirs:
        scene_id = scene_dir.name
        view_dirs = sorted(p for p in scene_dir.iterdir() if p.is_dir())

        if not view_dirs:
            continue

        for view_dir in view_dirs:
            view_id = view_dir.name
            sample_key = f"{scene_id}_{view_id}"

            try:
                view_data = load_render_view(view_dir)
                if view_data is None:
                    continue

                # Build instance metadata with per-object SDF info
                instances: List[Dict[str, Any]] = []
                for obj_id, box_info in view_data["boxes"].items():
                    sdf_result = compute_per_object_sdf(
                        obj_id=obj_id,
                        furniture_dir=furniture_dir,
                        sdf_cache_dir=sdf_cache_dir,
                        resolution=sdf_resolution,
                        n_surface_pts=n_surface_pts,
                    )

                    inst_record: Dict[str, Any] = {
                        "object_id": obj_id,
                        "class_id": 0,  # would be looked up from furniture category map
                        "category": box_info.get("category", "unknown"),
                        "bbox3d": box_info.get("center", [0]*3) + box_info.get("size", [1]*3),
                        "has_sdf": sdf_result is not None,
                    }
                    instances.append(inst_record)

                # Encode depth as bytes
                depth_buf = io.BytesIO()
                np.save(depth_buf, view_data["depth"])
                depth_bytes = depth_buf.getvalue()

                sample: Dict[str, Any] = {
                    "__key__": sample_key,
                    "rgb.png": view_data["rgb_bytes"],
                    "depth.npy": depth_bytes,
                    "instances.json": json.dumps(instances).encode("utf-8"),
                }

                yield sample_key, sample

            except Exception as e:
                warnings.warn(
                    f"[SKIP] {sample_key}: {e}\n{traceback.format_exc()[:300]}",
                    RuntimeWarning,
                )
                continue


def iter_object_samples(
    render_dir: Path,
    furniture_dir: Path,
    sdf_cache_dir: Path,
    sdf_resolution: int = 64,
    n_surface_pts: int = 2048,
) -> Generator[Tuple[str, Dict[str, Any]], None, None]:
    """Iterate over per-object samples (for Phase 1 training).

    For each scene/view/object combination that has a valid mask and SDF,
    emit an object-level sample.

    Args:
        render_dir: Root render directory.
        furniture_dir: 3D-FUTURE-model directory.
        sdf_cache_dir: SDF cache directory.
        sdf_resolution: SDF grid resolution.
        n_surface_pts: Surface point samples.

    Yields:
        (key, sample_dict) pairs.
    """
    scene_dirs = sorted(p for p in render_dir.iterdir() if p.is_dir())

    for scene_dir in scene_dirs:
        scene_id = scene_dir.name
        view_dirs = sorted(p for p in scene_dir.iterdir() if p.is_dir())

        for view_dir in view_dirs:
            view_id = view_dir.name

            try:
                view_data = load_render_view(view_dir)
                if view_data is None:
                    continue

                for obj_id, box_info in view_data["boxes"].items():
                    # Need object mask
                    if obj_id not in view_data["masks"]:
                        continue

                    # Need SDF
                    sdf_result = compute_per_object_sdf(
                        obj_id=obj_id,
                        furniture_dir=furniture_dir,
                        sdf_cache_dir=sdf_cache_dir,
                        resolution=sdf_resolution,
                        n_surface_pts=n_surface_pts,
                    )
                    if sdf_result is None:
                        continue

                    sdf_grid, surface_pts = sdf_result

                    sample_key = f"{scene_id}_{view_id}_{obj_id}"

                    # Encode SDF as float16 npy bytes
                    sdf_buf = io.BytesIO()
                    np.save(sdf_buf, sdf_grid.astype(np.float16))
                    sdf_bytes = sdf_buf.getvalue()

                    # Encode surface points
                    pts_buf = io.BytesIO()
                    np.save(pts_buf, surface_pts.astype(np.float32))
                    pts_bytes = pts_buf.getvalue()

                    # Encode bbox
                    bbox = {
                        "bbox": box_info.get("center", [0]*3) + box_info.get("size", [1]*3)
                    }
                    bbox_bytes = json.dumps(bbox).encode("utf-8")

                    sample = {
                        "__key__": sample_key,
                        "rgb.png": view_data["rgb_bytes"],
                        "mask.png": view_data["masks"][obj_id],
                        "sdf.npy": sdf_bytes,
                        "bbox.json": bbox_bytes,
                        "surface_pts.npy": pts_bytes,
                    }

                    yield sample_key, sample

            except Exception as e:
                warnings.warn(
                    f"[SKIP] {scene_id}/{view_id}: {e}",
                    RuntimeWarning,
                )
                continue


# ---------------------------------------------------------------------------
# Shard writer
# ---------------------------------------------------------------------------

def write_shards(
    sample_iter: Generator,
    output_dir: Path,
    prefix: str,
    shard_size: int = 1000,
    verbose: bool = True,
) -> int:
    """Write samples to WebDataset .tar shards.

    Args:
        sample_iter: Generator yielding (key, sample_dict) pairs.
        output_dir: Output directory for shards.
        prefix: Shard filename prefix (e.g., 'obj-train').
        shard_size: Maximum samples per shard.
        verbose: Show progress bar.

    Returns:
        Total number of samples written.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    shard_idx = 0
    sample_count_in_shard = 0
    total_samples = 0
    writer: Optional[wds.TarWriter] = None

    def open_new_shard() -> wds.TarWriter:
        shard_path = output_dir / f"{prefix}-{shard_idx:06d}.tar"
        return wds.TarWriter(str(shard_path))

    writer = open_new_shard()

    iter_obj = tqdm(sample_iter, desc=f"Writing {prefix}", unit="sample") \
        if verbose else sample_iter

    for key, sample in iter_obj:
        writer.write(sample)
        sample_count_in_shard += 1
        total_samples += 1

        if sample_count_in_shard >= shard_size:
            writer.close()
            shard_idx += 1
            sample_count_in_shard = 0
            writer = open_new_shard()

    if writer is not None:
        writer.close()

    return total_samples


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert rendered scenes to WebDataset shards."
    )
    parser.add_argument("--render_dir", type=Path, required=True,
                        help="Root render directory.")
    parser.add_argument("--furniture_dir", type=Path, required=True,
                        help="3D-FUTURE-model directory.")
    parser.add_argument("--output_dir", type=Path, required=True,
                        help="Output directory for .tar shards.")
    parser.add_argument("--sdf_cache_dir", type=Path, default=None,
                        help="SDF cache directory (default: output_dir/sdf_cache).")
    parser.add_argument("--shard_size", type=int, default=1000,
                        help="Maximum samples per shard.")
    parser.add_argument("--split", type=str, default="train",
                        choices=["train", "val", "test"],
                        help="Dataset split name.")
    parser.add_argument("--mode", type=str, default="object",
                        choices=["object", "scene"],
                        help="Build object or scene samples.")
    parser.add_argument("--sdf_resolution", type=int, default=64)
    parser.add_argument("--n_surface_pts", type=int, default=2048)
    args = parser.parse_args()

    if args.sdf_cache_dir is None:
        args.sdf_cache_dir = args.output_dir / "sdf_cache"

    args.sdf_cache_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"{args.mode}-{args.split}"

    print(f"Building {args.mode} dataset ({args.split} split)")
    print(f"  Render dir:   {args.render_dir}")
    print(f"  Furniture:    {args.furniture_dir}")
    print(f"  Output:       {args.output_dir}")
    print(f"  SDF cache:    {args.sdf_cache_dir}")

    if args.mode == "object":
        sample_iter = iter_object_samples(
            render_dir=args.render_dir,
            furniture_dir=args.furniture_dir,
            sdf_cache_dir=args.sdf_cache_dir,
            sdf_resolution=args.sdf_resolution,
            n_surface_pts=args.n_surface_pts,
        )
    else:
        sample_iter = iter_scene_samples(
            render_dir=args.render_dir,
            furniture_dir=args.furniture_dir,
            sdf_cache_dir=args.sdf_cache_dir,
            sdf_resolution=args.sdf_resolution,
            n_surface_pts=args.n_surface_pts,
        )

    total = write_shards(
        sample_iter=sample_iter,
        output_dir=args.output_dir,
        prefix=prefix,
        shard_size=args.shard_size,
        verbose=True,
    )

    print(f"\nDone. Total samples written: {total}")


if __name__ == "__main__":
    main()
