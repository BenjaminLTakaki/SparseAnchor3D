"""Model components for SparseAnchor3D."""

# backbone.py loads DINOv2 via torch.hub (network access on first use).
# Keep all imports here lazy-compatible: models can be imported individually
# without triggering the full chain.
from sparseanchor.models.anchor_generator import SparseAnchorGenerator, CrossAttnBlock
from sparseanchor.models.sdf_decoder import LocalSDFDecoder
from sparseanchor.models.scene_decomposer import SceneDecomposer

def __getattr__(name: str):
    if name in ("DINOv2Backbone", "SparseAnchor3DModel"):
        from sparseanchor.models.backbone import DINOv2Backbone as _B
        from sparseanchor.models.scene_model import SparseAnchor3DModel as _M
        globals()["DINOv2Backbone"] = _B
        globals()["SparseAnchor3DModel"] = _M
        return globals()[name]
    raise AttributeError(f"module 'sparseanchor.models' has no attribute {name!r}")

__all__ = [
    "DINOv2Backbone",
    "SparseAnchorGenerator",
    "CrossAttnBlock",
    "LocalSDFDecoder",
    "SceneDecomposer",
    "SparseAnchor3DModel",
]
