"""Headless Blender 4.x rendering script for 3D-FRONT scenes.

Run with:
    blender --background --python blender_render.py -- \\
        --scene_json /path/to/3DFRONT/scene.json \\
        --furniture_dir /path/to/3D-FUTURE-model \\
        --output_dir /path/to/output

Output structure per scene:
    {output_dir}/{scene_id}/{view_id:03d}/
        rgb.png
        depth.npy
        masks/{obj_id}.png
        boxes.json

Requires Blender 4.x with Python bundled (bpy 4.x API).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Blender imports - only available inside Blender Python environment
import bpy
import mathutils
import numpy as np


# ---------------------------------------------------------------------------
# Argument parsing (args after '--' separator)
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []

    parser = argparse.ArgumentParser(description="Render 3D-FRONT scene with Blender 4.x")
    parser.add_argument("--scene_json", type=Path, required=True,
                        help="Path to 3D-FRONT scene JSON.")
    parser.add_argument("--furniture_dir", type=Path, required=True,
                        help="Path to 3D-FUTURE-model directory.")
    parser.add_argument("--output_dir", type=Path, required=True,
                        help="Root output directory.")
    parser.add_argument("--n_views", type=int, default=8,
                        help="Number of orbit viewpoints.")
    parser.add_argument("--camera_height", type=float, default=1.5,
                        help="Camera height above scene floor (metres).")
    parser.add_argument("--orbit_radius", type=float, default=3.0,
                        help="Orbit radius around scene centre.")
    parser.add_argument("--resolution", type=int, default=1024,
                        help="Render resolution (square).")
    parser.add_argument("--samples", type=int, default=128,
                        help="Cycles samples per pixel.")
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Scene setup helpers
# ---------------------------------------------------------------------------

def clear_scene() -> None:
    """Remove all objects, lights, and cameras from the scene."""
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    # Remove orphan data
    for block_collection in [
        bpy.data.meshes,
        bpy.data.materials,
        bpy.data.lights,
        bpy.data.cameras,
        bpy.data.images,
    ]:
        for block in list(block_collection):
            if block.users == 0:
                block_collection.remove(block)


def configure_cycles(samples: int = 128) -> None:
    """Set up Cycles renderer with GPU if available."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True

    # Enable GPU rendering if available
    prefs = bpy.context.preferences
    cycles_prefs = prefs.addons["cycles"].preferences
    cycles_prefs.refresh_devices()

    # Prefer OPTIX > CUDA > HIP > CPU
    for device_type in ["OPTIX", "CUDA", "HIP", "METAL"]:
        if any(d.type == device_type for d in cycles_prefs.devices):
            cycles_prefs.compute_device_type = device_type
            scene.cycles.device = "GPU"
            for d in cycles_prefs.devices:
                d.use = d.type == device_type or d.type == "CPU"
            break
    else:
        scene.cycles.device = "CPU"


def set_render_resolution(resolution: int) -> None:
    scene = bpy.context.scene
    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100


def add_environment_light(strength: float = 1.5) -> None:
    """Add a neutral grey world environment for even lighting."""
    world = bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.8, 0.8, 0.8, 1.0)
    bg.inputs["Strength"].default_value = strength


def add_three_point_lighting(scene_center: Tuple[float, float, float]) -> None:
    """Add three-point lighting rig around scene center."""
    cx, cy, cz = scene_center
    light_configs = [
        ("Key", (cx + 3, cy - 2, cz + 4), 800),
        ("Fill", (cx - 3, cy + 1, cz + 3), 400),
        ("Back", (cx, cy + 4, cz + 2), 300),
    ]
    for name, loc, energy in light_configs:
        light_data = bpy.data.lights.new(name=name, type="AREA")
        light_data.energy = energy
        light_data.size = 2.0
        light_obj = bpy.data.objects.new(name=name, object_data=light_data)
        bpy.context.collection.objects.link(light_obj)
        light_obj.location = loc
        # Point towards scene center
        direction = (
            cx - loc[0],
            cy - loc[1],
            cz - loc[2],
        )
        rot_quat = mathutils.Vector(direction).to_track_quat("-Z", "Y")
        light_obj.rotation_euler = rot_quat.to_euler()


# ---------------------------------------------------------------------------
# 3D-FRONT JSON parsing
# ---------------------------------------------------------------------------

def load_3dfront_scene(
    scene_json_path: Path,
    furniture_dir: Path,
) -> Tuple[str, List[Dict[str, Any]], Tuple[float, float, float]]:
    """Parse 3D-FRONT JSON and load furniture mesh objects.

    Args:
        scene_json_path: Path to scene JSON.
        furniture_dir: Root directory of 3D-FUTURE-model assets.

    Returns:
        Tuple of (scene_id, objects_list, scene_center).
        objects_list: list of dicts with {id, model_id, mesh_path, transform, category}.
    """
    with open(scene_json_path, "r", encoding="utf-8") as f:
        scene_data = json.load(f)

    scene_id = scene_data.get("uid", scene_json_path.stem)

    # Build model id → furniture record map
    furniture_map: Dict[str, Dict] = {}
    for item in scene_data.get("furniture", []):
        jid = item.get("jid", "")
        furniture_map[jid] = item

    objects: List[Dict[str, Any]] = []

    for room in scene_data.get("scene", {}).get("room", []):
        for child in room.get("children", []):
            jid = child.get("jid", "")
            if jid not in furniture_map:
                continue
            furniture_rec = furniture_map[jid]
            model_id = furniture_rec.get("jid", jid)

            # Look for OBJ file in furniture directory
            obj_path = furniture_dir / model_id / "raw_model.obj"
            if not obj_path.exists():
                # Try alternate locations
                for candidate in furniture_dir.rglob(f"{model_id}/raw_model.obj"):
                    obj_path = candidate
                    break
            if not obj_path.exists():
                continue

            # Extract transform: position, rotation (quaternion), scale
            pos = child.get("pos", [0.0, 0.0, 0.0])
            rot = child.get("rot", [0.0, 0.0, 0.0, 1.0])  # xyzw quaternion
            scale = child.get("scale", [1.0, 1.0, 1.0])

            objects.append({
                "id": child.get("uid", f"{model_id}_{len(objects)}"),
                "model_id": model_id,
                "mesh_path": str(obj_path),
                "pos": pos,
                "rot": rot,
                "scale": scale,
                "category": furniture_rec.get("category", "unknown"),
            })

    # Compute scene center from object positions
    if objects:
        positions = np.array([o["pos"] for o in objects], dtype=np.float32)
        scene_center = tuple(positions.mean(axis=0).tolist())
    else:
        scene_center = (0.0, 0.0, 0.0)

    return scene_id, objects, scene_center


# ---------------------------------------------------------------------------
# Object loading
# ---------------------------------------------------------------------------

def import_object(obj_info: Dict[str, Any]) -> Optional[bpy.types.Object]:
    """Import a furniture mesh into the Blender scene and apply transform.

    Returns the imported Blender object, or None on failure.
    """
    mesh_path = obj_info["mesh_path"]
    try:
        bpy.ops.wm.obj_import(filepath=mesh_path)
    except Exception:
        try:
            # Legacy import for older Blender builds
            bpy.ops.import_scene.obj(filepath=mesh_path)
        except Exception:
            return None

    # The last selected objects are the newly imported ones
    imported = list(bpy.context.selected_objects)
    if not imported:
        return None

    # Join into single object if multiple were imported
    if len(imported) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for o in imported:
            o.select_set(True)
        bpy.context.view_layer.objects.active = imported[0]
        bpy.ops.object.join()
        imported = [bpy.context.view_layer.objects.active]

    obj = imported[0]
    obj.name = obj_info["id"]

    # Apply transform (3D-FRONT uses Y-up, Blender is Z-up)
    pos = obj_info["pos"]
    rot_xyzw = obj_info["rot"]
    scale = obj_info["scale"]

    obj.location = (pos[0], -pos[2], pos[1])  # Y-up → Z-up conversion

    # Convert xyzw quaternion to Blender (wxyz)
    q = mathutils.Quaternion((rot_xyzw[3], rot_xyzw[0], rot_xyzw[2], rot_xyzw[1]))
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = q

    obj.scale = (scale[0], scale[2], scale[1])

    return obj


# ---------------------------------------------------------------------------
# Camera orbit
# ---------------------------------------------------------------------------

def create_orbit_cameras(
    scene_center: Tuple[float, float, float],
    n_views: int,
    orbit_radius: float,
    camera_height: float,
) -> List[bpy.types.Object]:
    """Create N evenly-spaced orbit cameras around scene_center.

    Returns list of camera objects.
    """
    cx, cy, cz = scene_center
    cameras: List[bpy.types.Object] = []

    for i in range(n_views):
        angle = 2 * math.pi * i / n_views
        cam_x = cx + orbit_radius * math.cos(angle)
        cam_y = cy + orbit_radius * math.sin(angle)
        cam_z = cz + camera_height

        cam_data = bpy.data.cameras.new(f"Camera_{i:03d}")
        cam_data.lens = 35.0  # mm
        cam_data.clip_start = 0.01
        cam_data.clip_end = 100.0

        cam_obj = bpy.data.objects.new(f"Camera_{i:03d}", cam_data)
        bpy.context.collection.objects.link(cam_obj)
        cam_obj.location = (cam_x, cam_y, cam_z)

        # Point camera towards scene center
        direction = mathutils.Vector((cx - cam_x, cy - cam_y, cz - cam_z))
        rot_quat = direction.to_track_quat("-Z", "Y")
        cam_obj.rotation_euler = rot_quat.to_euler()

        cameras.append(cam_obj)

    return cameras


# ---------------------------------------------------------------------------
# Depth rendering helpers
# ---------------------------------------------------------------------------

def render_depth_to_npy(output_path: Path) -> None:
    """Configure compositor to output Z depth as OpenEXR, then convert to npy."""
    scene = bpy.context.scene
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()

    # Render layers node
    render_layers = tree.nodes.new("CompositorNodeRLayers")
    render_layers.location = (0, 0)

    # Normalize depth
    norm_node = tree.nodes.new("CompositorNodeNormalize")
    norm_node.location = (300, 0)

    # Output
    output_node = tree.nodes.new("CompositorNodeOutputFile")
    output_node.location = (600, 0)
    output_node.base_path = str(output_path.parent)
    output_node.file_slots[0].path = output_path.stem
    output_node.format.file_format = "OPEN_EXR"
    output_node.format.color_depth = "32"

    tree.links.new(render_layers.outputs["Depth"], norm_node.inputs[0])
    tree.links.new(norm_node.outputs[0], output_node.inputs[0])

    # Enable Z pass
    scene.view_layers["ViewLayer"].use_pass_z = True


def configure_compositor_rgb_only() -> None:
    """Configure compositor for plain RGB output (no depth pass)."""
    scene = bpy.context.scene
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()

    render_layers = tree.nodes.new("CompositorNodeRLayers")
    composite = tree.nodes.new("CompositorNodeComposite")
    tree.links.new(render_layers.outputs["Image"], composite.inputs["Image"])


# ---------------------------------------------------------------------------
# Instance mask rendering
# ---------------------------------------------------------------------------

def render_instance_masks(
    objects: List[Dict[str, Any]],
    output_mask_dir: Path,
    scene_center: Tuple[float, float, float],
) -> None:
    """Render per-object binary masks using cryptomatte or material override.

    Strategy: hide all objects, show one at a time, render silhouette.
    This is slow but robust without cryptomatte.
    """
    output_mask_dir.mkdir(parents=True, exist_ok=True)

    all_objs = [bpy.data.objects.get(o["id"]) for o in objects]
    all_objs = [o for o in all_objs if o is not None]

    scene = bpy.context.scene

    # Configure for mask rendering: use emission material
    mask_mat = bpy.data.materials.new(name="_mask_white")
    mask_mat.use_nodes = True
    bsdf = mask_mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        emission = mask_mat.node_tree.nodes.new("ShaderNodeEmission")
        emission.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        emission.inputs["Strength"].default_value = 1.0
        out = mask_mat.node_tree.nodes["Material Output"]
        mask_mat.node_tree.links.new(emission.outputs[0], out.inputs["Surface"])

    orig_engine = scene.render.engine
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 16  # Low samples for masks

    for obj_info in objects:
        obj = bpy.data.objects.get(obj_info["id"])
        if obj is None:
            continue

        # Hide all, show only this object
        for o in all_objs:
            o.hide_render = True

        obj.hide_render = False

        # Apply mask material
        orig_materials = list(obj.data.materials)
        obj.data.materials.clear()
        obj.data.materials.append(mask_mat)

        # Render
        mask_path = output_mask_dir / f"{obj_info['id']}.png"
        scene.render.filepath = str(mask_path)
        scene.render.image_settings.file_format = "PNG"
        bpy.ops.render.render(write_still=True)

        # Restore materials
        obj.data.materials.clear()
        for m in orig_materials:
            obj.data.materials.append(m)

    # Restore visibility
    for o in all_objs:
        o.hide_render = False

    # Clean up
    bpy.data.materials.remove(mask_mat)
    scene.render.engine = orig_engine


# ---------------------------------------------------------------------------
# Bounding box extraction
# ---------------------------------------------------------------------------

def extract_object_boxes(objects: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract 3D axis-aligned bounding boxes for all scene objects.

    Returns dict mapping object_id → {center, size, category}.
    """
    boxes: Dict[str, Any] = {}
    for obj_info in objects:
        blender_obj = bpy.data.objects.get(obj_info["id"])
        if blender_obj is None:
            continue
        # World-space bounding box corners
        world_corners = [
            blender_obj.matrix_world @ mathutils.Vector(c)
            for c in blender_obj.bound_box
        ]
        world_corners_np = np.array([(v.x, v.y, v.z) for v in world_corners])
        bbox_min = world_corners_np.min(axis=0)
        bbox_max = world_corners_np.max(axis=0)
        center = ((bbox_min + bbox_max) / 2.0).tolist()
        size = (bbox_max - bbox_min).tolist()

        boxes[obj_info["id"]] = {
            "center": center,
            "size": size,
            "category": obj_info["category"],
        }
    return boxes


# ---------------------------------------------------------------------------
# Main rendering loop
# ---------------------------------------------------------------------------

def render_scene(args: argparse.Namespace) -> None:
    clear_scene()
    configure_cycles(samples=args.samples)
    set_render_resolution(args.resolution)
    add_environment_light()

    # Load scene
    scene_id, objects, scene_center = load_3dfront_scene(
        args.scene_json, args.furniture_dir
    )

    print(f"[INFO] Scene: {scene_id}, {len(objects)} furniture objects")

    # Import all objects
    imported_count = 0
    for obj_info in objects:
        result = import_object(obj_info)
        if result is not None:
            imported_count += 1

    print(f"[INFO] Imported {imported_count}/{len(objects)} objects")

    add_three_point_lighting(scene_center)

    # Create cameras
    cameras = create_orbit_cameras(
        scene_center=scene_center,
        n_views=args.n_views,
        orbit_radius=args.orbit_radius,
        camera_height=args.camera_height,
    )

    # Pre-extract bounding boxes (same for all views)
    boxes = extract_object_boxes(objects)

    scene = bpy.context.scene
    scene.render.image_settings.file_format = "PNG"

    for view_idx, cam_obj in enumerate(cameras):
        view_dir = args.output_dir / scene_id / f"{view_idx:03d}"
        view_dir.mkdir(parents=True, exist_ok=True)

        # Set active camera
        scene.camera = cam_obj

        # --- RGB render ---
        configure_compositor_rgb_only()
        rgb_path = view_dir / "rgb.png"
        scene.render.filepath = str(rgb_path)
        bpy.ops.render.render(write_still=True)

        # --- Depth render ---
        depth_exr_path = view_dir / "depth_raw.exr"
        render_depth_to_npy(depth_exr_path)
        scene.render.filepath = str(depth_exr_path)
        bpy.ops.render.render(write_still=True)

        # Load EXR and save as npy
        exr_files = list(view_dir.glob("depth_raw*.exr"))
        if exr_files:
            exr_path = exr_files[0]
            img = bpy.data.images.load(str(exr_path))
            pix = np.array(img.pixels[:]).reshape(args.resolution, args.resolution, 4)
            depth_np = pix[:, :, 0].astype(np.float32)  # R channel = normalized depth
            depth_np = depth_np[::-1, :]  # Blender stores rows bottom-up
            np.save(str(view_dir / "depth.npy"), depth_np)
            bpy.data.images.remove(img)
            exr_path.unlink(missing_ok=True)

        # --- Instance masks ---
        mask_dir = view_dir / "masks"
        render_instance_masks(objects, mask_dir, scene_center)

        # --- Bounding boxes JSON ---
        boxes_path = view_dir / "boxes.json"
        with open(boxes_path, "w") as f:
            json.dump(boxes, f, indent=2)

        print(f"[INFO] Rendered view {view_idx:03d}/{args.n_views}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = parse_args()
    render_scene(args)
    print("[INFO] Rendering complete.")
