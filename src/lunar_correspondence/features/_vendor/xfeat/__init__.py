"""Official XFeat inference architecture vendored from verlab/accelerated_features (CVPR 2024)."""
from .xfeat import XFeat
from .model import XFeatModel

__all__ = ["XFeat", "XFeatModel"]
