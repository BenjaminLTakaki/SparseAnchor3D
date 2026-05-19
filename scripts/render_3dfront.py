"""CLI: Render all 3D-FRONT scenes using headless Blender.

Discovers scene JSON files in a directory and dispatches parallel
Blender render jobs. Skips already-rendered scenes.

Usage:
    python scripts/render_3dfront.py \\
        --scene_dir /path/to/3D-FRONT \\
        --furniture_dir /path/to/3D-FUTURE-model \\
        --output_dir /path/to/renders \\
        --blender /path/to/blender \\
        --n_workers 4 \\
        --n_views 8
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional, Tuple

from tqdm import tqdm


# ---------------------------------------------------------------------------
# Worker function
# ---------------------------------------------------------------------------

def render_one_scene(
    blender_bin: str,
    scene_json: Path,
    furniture_dir: Path,
    output_dir: Path,
    n_views: int,
    camera_height: float,
    orbit_radius: float,
    resolution: int,
    samples: int,
    blender_script: Path,
) -> Tuple[str, bool, str]:
    """Render a single 3D-FRONT scene with Blender.

    Args:
        blender_bin: Path to Blender executable.
        scene_json: Path to scene JSON file.
        furniture_dir: Path to 3D-FUTURE-model directory.
        output_dir: Root output directory.
        n_views: Number of viewpoints.
        camera_height: Camera height in metres.
        orbit_radius: Orbit radius in metres.
        resolution: Render resolution.
        samples: Cycles samples per pixel.
        blender_script: Path to blender_render.py script.

    Returns:
        Tuple of (scene_id, success, error_message).
    """
    scene_id = scene_json.stem

    # Check if already rendered (look for at least one rgb.png)
    expected_rgb = output_dir / scene_id / "000" / "rgb.png"
    if expected_rgb.exists():
        return scene_id, True, "already_rendered"

    cmd = [
        blender_bin,
        "--background",
        "--python", str(blender_script),
        "--",
        "--scene_json", str(scene_json),
        "--furniture_dir", str(furniture_dir),
        "--output_dir", str(output_dir),
        "--n_views", str(n_views),
        "--camera_height", str(camera_height),
        "--orbit_radius", str(orbit_radius),
        "--resolution", str(resolution),
        "--samples", str(samples),
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,  # 10 minute timeout per scene
        )
        if result.returncode != 0:
            error_msg = result.stderr[-500:] if result.stderr else "Unknown error"
            return scene_id, False, error_msg
        return scene_id, True, ""
    except subprocess.TimeoutExpired:
        return scene_id, False, "Timeout after 600s"
    except Exception as e:
        return scene_id, False, str(e)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render all 3D-FRONT scenes with Blender."
    )
    parser.add_argument(
        "--scene_dir", type=Path, required=True,
        help="Directory containing 3D-FRONT scene JSON files."
    )
    parser.add_argument(
        "--furniture_dir", type=Path, required=True,
        help="3D-FUTURE-model root directory."
    )
    parser.add_argument(
        "--output_dir", type=Path, required=True,
        help="Root output directory for renders."
    )
    parser.add_argument(
        "--blender", type=str, default="blender",
        help="Path to Blender 4.x executable (default: 'blender' on PATH)."
    )
    parser.add_argument(
        "--n_workers", type=int, default=4,
        help="Number of parallel Blender processes."
    )
    parser.add_argument(
        "--n_views", type=int, default=8,
        help="Number of orbit viewpoints per scene."
    )
    parser.add_argument(
        "--camera_height", type=float, default=1.5,
        help="Camera height above floor in metres."
    )
    parser.add_argument(
        "--orbit_radius", type=float, default=3.0,
        help="Orbit radius around scene centre."
    )
    parser.add_argument(
        "--resolution", type=int, default=1024,
        help="Render resolution (square)."
    )
    parser.add_argument(
        "--samples", type=int, default=128,
        help="Cycles samples per pixel."
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Limit to first N scenes (for testing)."
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Locate Blender render script
    script_dir = Path(__file__).parent.parent
    blender_script = script_dir / "sparseanchor" / "render" / "blender_render.py"
    if not blender_script.exists():
        print(f"[ERROR] Blender script not found: {blender_script}")
        sys.exit(1)

    # Discover scene JSONs
    scene_jsons: List[Path] = sorted(args.scene_dir.glob("*.json"))
    if args.limit is not None:
        scene_jsons = scene_jsons[: args.limit]

    if not scene_jsons:
        print(f"[ERROR] No scene JSON files found in {args.scene_dir}")
        sys.exit(1)

    print(f"Found {len(scene_jsons)} scenes. Using {args.n_workers} workers.")

    # Dispatch jobs
    n_success = 0
    n_skipped = 0
    n_failed = 0
    failed_scenes: List[str] = []

    with ProcessPoolExecutor(max_workers=args.n_workers) as executor:
        futures = {
            executor.submit(
                render_one_scene,
                args.blender,
                scene_json,
                args.furniture_dir,
                args.output_dir,
                args.n_views,
                args.camera_height,
                args.orbit_radius,
                args.resolution,
                args.samples,
                blender_script,
            ): scene_json.stem
            for scene_json in scene_jsons
        }

        with tqdm(total=len(scene_jsons), desc="Rendering scenes", unit="scene") as pbar:
            for future in as_completed(futures):
                scene_id, success, msg = future.result()
                if msg == "already_rendered":
                    n_skipped += 1
                    pbar.set_postfix(ok=n_success, skip=n_skipped, fail=n_failed)
                elif success:
                    n_success += 1
                    pbar.set_postfix(ok=n_success, skip=n_skipped, fail=n_failed)
                else:
                    n_failed += 1
                    failed_scenes.append(scene_id)
                    pbar.set_postfix(ok=n_success, skip=n_skipped, fail=n_failed)
                    tqdm.write(f"[FAIL] {scene_id}: {msg[:100]}")
                pbar.update(1)

    print(
        f"\nDone. Success: {n_success}, Skipped: {n_skipped}, Failed: {n_failed}"
    )
    if failed_scenes:
        failed_log = args.output_dir / "failed_scenes.txt"
        failed_log.write_text("\n".join(failed_scenes))
        print(f"Failed scene IDs saved to {failed_log}")


if __name__ == "__main__":
    main()
