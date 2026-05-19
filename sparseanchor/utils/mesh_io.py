"""Mesh I/O utilities for SparseAnchor3D.

Implements:
  - export_scene_glb: Assemble per-object meshes into a GLB scene.
  - normalize_mesh: Center and scale vertices to [-1, 1]³.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import trimesh
import trimesh.transformations as tf


def normalize_mesh(
    verts: torch.Tensor,
    faces: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Center and uniformly scale mesh vertices to fit in [-1, 1]³.

    The aspect ratio is preserved; the longest axis maps to [-1, 1].

    Args:
        verts: [V, 3] float tensor of vertex positions.
        faces: [F, 3] int tensor of face indices.

    Returns:
        Tuple of (normalized_verts, faces) where faces is unchanged.
    """
    if verts.shape[0] == 0:
        return verts, faces

    v_min = verts.min(dim=0).values   # [3]
    v_max = verts.max(dim=0).values   # [3]
    center = (v_min + v_max) / 2.0
    extent = (v_max - v_min).max().clamp(min=1e-8)

    normalized = (verts - center) / (extent / 2.0)
    return normalized, faces


def export_scene_glb(
    object_meshes: List[Tuple[torch.Tensor, torch.Tensor, str]],
    transforms: List[torch.Tensor],
    output_path: str | Path,
) -> None:
    """Export a scene as a GLB file with per-object mesh nodes.

    Each object becomes a named mesh node in the GLB scene hierarchy,
    positioned according to its 4x4 transform matrix.

    Args:
        object_meshes: List of (verts, faces, name) tuples.
            - verts: [V, 3] float tensor (world-local coordinates).
            - faces: [F, 3] int tensor.
            - name: Human-readable object name (e.g. "chair_0").
        transforms: List of [4, 4] float transform matrices (one per object).
            These are applied to each mesh before placement in the scene.
        output_path: Output path for the .glb file. Parent directory
            must exist.

    Raises:
        ValueError: If len(object_meshes) != len(transforms).
    """
    if len(object_meshes) != len(transforms):
        raise ValueError(
            f"Number of meshes ({len(object_meshes)}) must match "
            f"number of transforms ({len(transforms)})."
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build trimesh Scene
    scene = trimesh.Scene()

    for (verts, faces, name), transform in zip(object_meshes, transforms):
        if verts.shape[0] == 0 or faces.shape[0] == 0:
            continue

        # Convert to numpy
        verts_np = verts.detach().cpu().float().numpy()
        faces_np = faces.detach().cpu().long().numpy()

        # Create trimesh mesh
        mesh = trimesh.Trimesh(
            vertices=verts_np,
            faces=faces_np,
            process=False,  # Don't auto-clean to preserve our SDF-derived mesh
        )

        # Attempt to compute vertex normals for better visual quality
        try:
            mesh.vertex_normals  # triggers computation if not cached
        except Exception:
            pass

        # Apply 4x4 transform
        if isinstance(transform, torch.Tensor):
            transform_np = transform.detach().cpu().float().numpy()
        else:
            transform_np = np.array(transform, dtype=np.float32)

        # Add to scene with transform
        scene.add_geometry(
            geometry=mesh,
            node_name=name,
            geom_name=name,
            transform=transform_np,
        )

    # Export as GLB (binary GLTF)
    glb_bytes = scene.export(file_type="glb")
    with open(output_path, "wb") as f:
        f.write(glb_bytes)


def load_mesh_from_file(
    path: str | Path,
    normalize: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load a mesh from OBJ/GLB/PLY file using trimesh.

    Args:
        path: Path to mesh file.
        normalize: If True, normalize to [-1, 1]³.

    Returns:
        (verts, faces) as float32 and int64 torch tensors.
    """
    path = Path(path)
    scene_or_mesh = trimesh.load(str(path), force="mesh")

    if isinstance(scene_or_mesh, trimesh.Scene):
        geometries = list(scene_or_mesh.geometry.values())
        if not geometries:
            return torch.zeros((0, 3)), torch.zeros((0, 3), dtype=torch.long)
        mesh = trimesh.util.concatenate(geometries)
    else:
        mesh = scene_or_mesh

    verts = torch.from_numpy(mesh.vertices.astype(np.float32))
    faces = torch.from_numpy(mesh.faces.astype(np.int64))

    if normalize:
        verts, faces = normalize_mesh(verts, faces)

    return verts, faces
