"""Camera utility functions for SparseAnchor3D.

Implements:
  - rotation_6d_to_matrix: 6D → SO(3) via Gram-Schmidt (Zhou et al. 2019)
  - build_projection_matrix: standard perspective projection
  - project_points: world → image coordinates
  - unproject_depth: depth map → 3D point cloud
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F


def rotation_6d_to_matrix(r6d: torch.Tensor) -> torch.Tensor:
    """Convert 6D rotation representation to 3x3 rotation matrix.

    Based on "On the Continuity of Rotation Representations in Neural
    Networks" (Zhou et al., CVPR 2019). Uses Gram-Schmidt orthonormalization.

    Args:
        r6d: [..., 6] tensor containing two column vectors (a1, a2) of R.

    Returns:
        [..., 3, 3] rotation matrices.
    """
    # Split into two 3-vectors
    a1 = r6d[..., :3]   # first column candidate
    a2 = r6d[..., 3:6]  # second column candidate

    # Gram-Schmidt
    b1 = F.normalize(a1, dim=-1)                        # [..., 3]
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1 # orthogonalize
    b2 = F.normalize(b2, dim=-1)                        # [..., 3]
    b3 = torch.cross(b1, b2, dim=-1)                    # [..., 3]

    # Stack columns → [..., 3, 3]
    matrix = torch.stack([b1, b2, b3], dim=-1)  # columns of R
    return matrix


def build_projection_matrix(
    fov_degrees: float,
    near: float = 0.01,
    far: float = 100.0,
    aspect: float = 1.0,
) -> torch.Tensor:
    """Build a 4x4 OpenGL-style perspective projection matrix.

    Args:
        fov_degrees: Vertical field of view in degrees.
        near: Near plane distance.
        far: Far plane distance.
        aspect: Width / height aspect ratio.

    Returns:
        [4, 4] float32 projection matrix.
    """
    fov_rad = math.radians(fov_degrees)
    f = 1.0 / math.tan(fov_rad / 2.0)  # focal length in NDC units

    proj = torch.zeros(4, 4, dtype=torch.float32)
    proj[0, 0] = f / aspect
    proj[1, 1] = f
    proj[2, 2] = (far + near) / (near - far)
    proj[2, 3] = (2.0 * far * near) / (near - far)
    proj[3, 2] = -1.0
    return proj


def build_projection_matrix_batch(
    fov_degrees: torch.Tensor,
    near: float = 0.01,
    far: float = 100.0,
    aspect: float = 1.0,
) -> torch.Tensor:
    """Batched version of build_projection_matrix.

    Args:
        fov_degrees: [B] tensor of FOV values in degrees.
        near: Near plane.
        far: Far plane.
        aspect: Aspect ratio.

    Returns:
        [B, 4, 4] projection matrices.
    """
    B = fov_degrees.shape[0]
    device = fov_degrees.device

    fov_rad = fov_degrees * (math.pi / 180.0)
    f = 1.0 / torch.tan(fov_rad / 2.0)  # [B]

    proj = torch.zeros(B, 4, 4, device=device, dtype=torch.float32)
    proj[:, 0, 0] = f / aspect
    proj[:, 1, 1] = f
    proj[:, 2, 2] = (far + near) / (near - far)
    proj[:, 2, 3] = (2.0 * far * near) / (near - far)
    proj[:, 3, 2] = -1.0
    return proj


def project_points(
    points_3d: torch.Tensor,
    camera_matrix: torch.Tensor,
    image_size: Optional[tuple] = None,
) -> torch.Tensor:
    """Project 3D world-space points to 2D image coordinates.

    Args:
        points_3d: [B, N, 3] 3D points in camera or world space.
        camera_matrix: [B, 4, 4] camera projection matrix (P) or MVP matrix.
        image_size: Optional (H, W). If provided, output is in pixel coords
                    [0, W) x [0, H). Otherwise output is in NDC [-1, 1].

    Returns:
        [B, N, 2] projected 2D coordinates (xy).
    """
    B, N, _ = points_3d.shape
    device = points_3d.device

    # Homogeneous coordinates [B, N, 4]
    ones = torch.ones(B, N, 1, device=device, dtype=points_3d.dtype)
    pts_h = torch.cat([points_3d, ones], dim=-1)  # [B, N, 4]

    # Apply matrix [B, N, 4] = [B, N, 4] @ [B, 4, 4]^T
    pts_proj = torch.bmm(pts_h, camera_matrix.transpose(1, 2))  # [B, N, 4]

    # Perspective divide
    w = pts_proj[..., 3:4].clamp(min=1e-8)
    ndc = pts_proj[..., :2] / w  # [B, N, 2] in NDC

    if image_size is not None:
        H, W = image_size
        # NDC [-1,1] → pixel [0,W) x [0,H)
        px = (ndc[..., 0] + 1.0) * 0.5 * W
        py = (1.0 - ndc[..., 1]) * 0.5 * H  # Y flipped
        return torch.stack([px, py], dim=-1)

    return ndc


def unproject_depth(
    depth_map: torch.Tensor,
    camera_intrinsics: torch.Tensor,
) -> torch.Tensor:
    """Lift a depth map to a 3D point cloud using camera intrinsics.

    Args:
        depth_map: [B, H, W] depth values (metric, in camera space).
        camera_intrinsics: [B, 3, 3] intrinsic matrix K with:
            [[fx, 0, cx],
             [0, fy, cy],
             [0,  0,  1]]

    Returns:
        points_3d: [B, H*W, 3] 3D points in camera space.
    """
    B, H, W = depth_map.shape
    device = depth_map.device

    # Build pixel grid
    u = torch.arange(W, device=device, dtype=torch.float32)
    v = torch.arange(H, device=device, dtype=torch.float32)
    grid_v, grid_u = torch.meshgrid(v, u, indexing="ij")  # [H, W] each

    # Flatten
    u_flat = grid_u.reshape(1, -1).expand(B, -1)   # [B, H*W]
    v_flat = grid_v.reshape(1, -1).expand(B, -1)   # [B, H*W]
    d_flat = depth_map.reshape(B, -1)               # [B, H*W]

    # Unproject: X = (u - cx) * d / fx, Y = (v - cy) * d / fy, Z = d
    fx = camera_intrinsics[:, 0, 0:1]   # [B, 1]
    fy = camera_intrinsics[:, 1, 1:2]   # [B, 1]
    cx = camera_intrinsics[:, 0, 2:3]   # [B, 1]
    cy = camera_intrinsics[:, 1, 2:3]   # [B, 1]

    X = (u_flat - cx) * d_flat / fx.clamp(min=1e-8)   # [B, H*W]
    Y = (v_flat - cy) * d_flat / fy.clamp(min=1e-8)   # [B, H*W]
    Z = d_flat                                          # [B, H*W]

    points_3d = torch.stack([X, Y, Z], dim=-1)  # [B, H*W, 3]
    return points_3d
