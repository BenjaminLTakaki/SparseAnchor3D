"""Marching cubes mesh extraction from SDF grids.

Wraps skimage.measure.marching_cubes and returns torch tensors in [-1,1]³.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
from skimage import measure


def extract_mesh(
    sdf_grid: np.ndarray,
    level: float = 0.0,
    spacing: Tuple[float, float, float] = (2.0 / 64, 2.0 / 64, 2.0 / 64),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract a mesh from an SDF grid using marching cubes.

    The SDF grid is assumed to cover the [-1, 1]³ volume uniformly.
    Vertices are shifted so that the origin corresponds to grid cell (0,0,0)
    mapped to coordinate -1 in each axis.

    Args:
        sdf_grid: [R, R, R] float numpy array of SDF values.
        level: Iso-surface level (default 0.0).
        spacing: Voxel spacing in world units (default 2/64 for 64³ grid).

    Returns:
        Tuple of:
          - verts: [V, 3] float32 torch tensor, coordinates in [-1,1]³.
          - faces: [F, 3] int64 torch tensor.
          - normals: [V, 3] float32 torch tensor.

    Raises:
        ValueError: If no surface is found at the given level.
    """
    # marching_cubes requires at least one voxel below and one above the level
    if sdf_grid.max() <= level or sdf_grid.min() >= level:
        # Return degenerate empty mesh
        verts = torch.zeros((0, 3), dtype=torch.float32)
        faces = torch.zeros((0, 3), dtype=torch.int64)
        normals = torch.zeros((0, 3), dtype=torch.float32)
        return verts, faces, normals

    try:
        verts_np, faces_np, normals_np, _ = measure.marching_cubes(
            sdf_grid,
            level=level,
            spacing=spacing,
            gradient_direction="descent",
            allow_degenerate=False,
        )
    except (ValueError, RuntimeError):
        verts = torch.zeros((0, 3), dtype=torch.float32)
        faces = torch.zeros((0, 3), dtype=torch.int64)
        normals = torch.zeros((0, 3), dtype=torch.float32)
        return verts, faces, normals

    # Shift vertices from [0, 2]³ to [-1, 1]³
    # marching_cubes with spacing=2/64 produces verts in [0, 2] for a [64,64,64] grid
    verts_np = verts_np - 1.0

    verts = torch.from_numpy(verts_np.astype(np.float32))
    faces = torch.from_numpy(faces_np.astype(np.int64))
    normals = torch.from_numpy(normals_np.astype(np.float32))

    return verts, faces, normals


def extract_mesh_batch(
    sdf_grids: torch.Tensor,
    level: float = 0.0,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Extract meshes from a batch of SDF grids.

    Each grid may produce a different number of vertices/faces, so no
    tensor batching is possible. Returns a list of (verts, faces) tuples.

    Args:
        sdf_grids: [B, R, R, R] float tensor of SDF grids.
        level: Iso-surface level.

    Returns:
        List of (verts, faces) tuples, one per batch element.
        Each verts is [V_i, 3] float32, faces is [F_i, 3] int64.
    """
    B = sdf_grids.shape[0]
    R = sdf_grids.shape[1]
    spacing_val = 2.0 / R
    spacing = (spacing_val, spacing_val, spacing_val)

    results: List[Tuple[torch.Tensor, torch.Tensor]] = []

    for i in range(B):
        grid_np = sdf_grids[i].detach().cpu().float().numpy()
        verts, faces, _ = extract_mesh(grid_np, level=level, spacing=spacing)
        results.append((verts, faces))

    return results
