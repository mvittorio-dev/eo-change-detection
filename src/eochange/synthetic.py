"""Synthetic bi-temporal scenes with known change, for demos, tests and teaching."""
import numpy as np
from scipy import ndimage

# Typical surface reflectance (blue, green, red, nir, swir1, swir2)
SPECTRA = {
    "forest":  [0.03, 0.06, 0.04, 0.35, 0.16, 0.07],
    "crop":    [0.05, 0.09, 0.07, 0.30, 0.22, 0.12],
    "burn":    [0.04, 0.05, 0.07, 0.10, 0.20, 0.22],
    "urban":   [0.12, 0.14, 0.16, 0.22, 0.28, 0.24],
    "water":   [0.06, 0.07, 0.04, 0.02, 0.01, 0.01],
}
CHANGE_LABELS = {0: "no change", 1: "burn scar", 2: "new construction", 3: "flooding"}


def _blob(rows, cols, cy, cx, r, rng):
    yy, xx = np.mgrid[:rows, :cols]
    noise = rng.normal(0, r * 0.15, size=(rows, cols))
    return (yy - cy) ** 2 + (xx - cx) ** 2 < (r + noise) ** 2


def make_scene_pair(rows=200, cols=200, seed=0, gain=1.1, offset=0.01, noise=0.01):
    """Return (img1, img2, change_label) with shape (6, rows, cols).

    ``gain``/``offset`` simulate radiometric differences between acquisitions
    (which IR-MAD should be invariant to).
    """
    rng = np.random.default_rng(seed)
    field = ndimage.gaussian_filter(rng.normal(size=(rows, cols)), sigma=min(rows, cols) / 20)
    base = (field > 0).astype(int)  # forest / crop mosaic
    img1 = np.where(base[None] == 0,
                    np.array(SPECTRA["forest"])[:, None, None],
                    np.array(SPECTRA["crop"])[:, None, None]).astype(float)
    # persistent within-class texture (soil, canopy density) shared by both dates
    texture = ndimage.gaussian_filter(rng.normal(size=(6, rows, cols)), sigma=(0, 3, 3))
    img1 = img1 * (1 + 0.35 * texture / texture.std())
    img2 = img1.copy()
    label = np.zeros((rows, cols), int)
    events = [(1, "burn", (0.3, 0.3, 0.12)), (2, "urban", (0.7, 0.25, 0.07)),
              (3, "water", (0.6, 0.7, 0.10)), (1, "burn", (0.2, 0.75, 0.06))]
    for k, cover, (fy, fx, fr) in events:
        m = _blob(rows, cols, fy * rows, fx * cols, fr * min(rows, cols), rng) & (label == 0)
        img2[:, m] = np.array(SPECTRA[cover])[:, None] * (1 + 0.1 * texture[:, m] / texture.std())
        label[m] = k
    img1 += rng.normal(0, noise, img1.shape)
    img2 = gain * img2 + offset + rng.normal(0, noise, img2.shape)
    return img1.clip(0, 1), img2.clip(0, 1), label
