"""Geometry utilities for SparseAnchor3D."""

# skimage is required by marching_cubes — lazy import so missing skimage
# doesn't break importing other sub-modules.
def __getattr__(name: str):
    if name in ("extract_mesh", "extract_mesh_batch"):
        from sparseanchor.geometry.marching_cubes import extract_mesh, extract_mesh_batch
        globals()["extract_mesh"] = extract_mesh
        globals()["extract_mesh_batch"] = extract_mesh_batch
        return globals()[name]
    raise AttributeError(f"module 'sparseanchor.geometry' has no attribute {name!r}")

__all__ = ["extract_mesh", "extract_mesh_batch"]
