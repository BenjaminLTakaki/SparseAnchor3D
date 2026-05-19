"""Utility modules for SparseAnchor3D."""

from sparseanchor.utils.camera import (
    rotation_6d_to_matrix,
    build_projection_matrix,
    project_points,
    unproject_depth,
)

# mesh_io requires trimesh — import lazily to avoid failing when it's absent
def __getattr__(name: str):
    if name in ("export_scene_glb", "normalize_mesh"):
        from sparseanchor.utils.mesh_io import export_scene_glb, normalize_mesh
        globals()["export_scene_glb"] = export_scene_glb
        globals()["normalize_mesh"] = normalize_mesh
        return globals()[name]
    raise AttributeError(f"module 'sparseanchor.utils' has no attribute {name!r}")

__all__ = [
    "rotation_6d_to_matrix",
    "build_projection_matrix",
    "project_points",
    "unproject_depth",
    "export_scene_glb",
    "normalize_mesh",
]
