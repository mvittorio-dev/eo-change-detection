"""eochange — multi-temporal change detection for optical Earth-observation imagery."""
from .indices import ndvi, ndwi, nbr, ndbi, dnbr_severity
from .change import change_vector_analysis, irmad, otsu_threshold
from .classify import bitemporal_features, train_change_classifier
from .synthetic import make_scene_pair

__all__ = [
    "ndvi", "ndwi", "nbr", "ndbi", "dnbr_severity",
    "change_vector_analysis", "irmad", "otsu_threshold",
    "bitemporal_features", "train_change_classifier", "make_scene_pair",
]
__version__ = "0.1.0"
