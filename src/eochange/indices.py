"""Spectral indices. Inputs are reflectance arrays (0–1) of identical shape.

Band naming follows Sentinel-2 (B04 red, B08 NIR, B03 green, B11 SWIR1, B12 SWIR2);
the same formulas apply to Landsat 8/9 with the equivalent bands.
"""
import numpy as np

_EPS = 1e-9


def _nd(a, b):
    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    return (a - b) / (a + b + _EPS)


def ndvi(nir, red):
    """Normalized Difference Vegetation Index (Rouse et al., 1974)."""
    return _nd(nir, red)


def ndwi(green, nir):
    """Normalized Difference Water Index (McFeeters, 1996)."""
    return _nd(green, nir)


def nbr(nir, swir2):
    """Normalized Burn Ratio (Key & Benson, 2006)."""
    return _nd(nir, swir2)


def ndbi(swir1, nir):
    """Normalized Difference Built-up Index (Zha et al., 2003)."""
    return _nd(swir1, nir)


# USGS FIREMON dNBR severity thresholds (unscaled dNBR).
SEVERITY_CLASSES = {
    0: "enhanced regrowth",
    1: "unburned",
    2: "low severity",
    3: "moderate-low severity",
    4: "moderate-high severity",
    5: "high severity",
}
_SEVERITY_BREAKS = [-0.1, 0.1, 0.27, 0.44, 0.66]


def dnbr_severity(nbr_pre, nbr_post):
    """Return (dNBR, severity class 0–5) following Key & Benson (2006)."""
    d = np.asarray(nbr_pre) - np.asarray(nbr_post)
    return d, np.digitize(d, _SEVERITY_BREAKS)
