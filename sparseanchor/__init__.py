"""SparseAnchor3D: Single-image 3D indoor scene reconstruction via sparse anchor latents."""

# Imports are intentionally lazy here so optional dependencies (trimesh, nvdiffrast,
# torch.hub DINOv2) don't block importing individual sub-modules.
__all__ = [
    "SparseAnchor3DModel",
    "DINOv2Backbone",
    "SparseAnchorGenerator",
    "LocalSDFDecoder",
    "SceneDecomposer",
]
