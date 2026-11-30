"""Unsupervised bi-temporal change detection.

* Change Vector Analysis (CVA) — magnitude and direction of spectral change.
* IR-MAD — Iteratively Re-weighted Multivariate Alteration Detection
  (Nielsen, 2007, IEEE TIP 16(2)). Invariant to linear radiometric differences
  between dates (sensor gain, atmosphere, season), which makes it a robust
  default when images are not perfectly harmonised.
* Otsu thresholding to turn a continuous change score into a mask.
"""
import numpy as np
from scipy import linalg, stats


def _to_pixels(img):
    img = np.asarray(img, dtype="float64")
    if img.ndim != 3:
        raise ValueError("expected (bands, rows, cols) array")
    b, r, c = img.shape
    return img.reshape(b, -1).T, (r, c)


def change_vector_analysis(img1, img2):
    """Return (magnitude, direction_radians) for (bands, rows, cols) inputs.

    Direction is the angle in the plane of the first two bands, useful to
    separate e.g. vegetation loss from vegetation gain.
    """
    d = np.asarray(img2, dtype="float64") - np.asarray(img1, dtype="float64")
    mag = np.sqrt((d ** 2).sum(axis=0))
    direction = np.arctan2(d[1], d[0]) if d.shape[0] > 1 else np.zeros_like(mag)
    return mag, direction


def otsu_threshold(x, bins=256):
    """Otsu (1979) threshold maximising between-class variance."""
    x = np.asarray(x, dtype="float64").ravel()
    x = x[np.isfinite(x)]
    hist, edges = np.histogram(x, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = ((hist * centers).sum() - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(centers[np.argmax(between)])


def irmad(img1, img2, max_iter=50, tol=1e-6):
    """Iteratively re-weighted MAD transformation.

    Returns a dict with
      ``mad``      – (bands, rows, cols) MAD variates (lowest correlation first)
      ``chi2``     – (rows, cols) chi-square change statistic (robustly calibrated)
      ``p_change`` – (rows, cols) probability of change (chi-square CDF, p = bands)
      ``rho``      – canonical correlations
      ``iterations``
    """
    X, shape = _to_pixels(img1)
    Y, _ = _to_pixels(img2)
    n, p = X.shape
    w = np.ones(n)
    rho_old = np.zeros(p)
    for it in range(1, max_iter + 1):
        sw = w.sum()
        mx = (w[:, None] * X).sum(0) / sw
        my = (w[:, None] * Y).sum(0) / sw
        Xc, Yc = X - mx, Y - my
        Sxx = (w[:, None] * Xc).T @ Xc / sw
        Syy = (w[:, None] * Yc).T @ Yc / sw
        Sxy = (w[:, None] * Xc).T @ Yc / sw
        Syy_inv = linalg.inv(Syy)
        evals, A = linalg.eigh(Sxy @ Syy_inv @ Sxy.T, Sxx)  # ascending rho^2
        rho = np.sqrt(np.clip(evals, 0, 1))
        B = Syy_inv @ Sxy.T @ A
        B /= np.sqrt(np.einsum("ij,ik,kj->j", B, Syy, B))
        U, V = Xc @ A, Yc @ B
        mad = U - V
        var_mad = np.maximum(2 * (1 - rho), 1e-12)
        chi2 = (mad ** 2 / var_mad).sum(1)
        w = 1 - stats.chi2.cdf(chi2, p)
        if np.max(np.abs(rho - rho_old)) < tol:
            break
        rho_old = rho
    # Final calibration: the re-weighting favours pixels with small MADs, which
    # shrinks the weighted variance and inflates chi-square. Re-scale each MAD
    # variate with a robust (median absolute deviation) estimate of its
    # no-change spread, valid while < 50 % of pixels have changed.
    med = np.median(mad, axis=0)
    robust_var = (1.4826 * np.median(np.abs(mad - med), axis=0)) ** 2
    chi2 = (((mad - med) ** 2) / np.maximum(robust_var, 1e-12)).sum(1)
    r, c = shape
    return {
        "mad": mad.T.reshape(p, r, c),
        "chi2": chi2.reshape(r, c),
        "p_change": stats.chi2.cdf(chi2, p).reshape(r, c),
        "rho": rho,
        "iterations": it,
    }
