import numpy as np
from eochange import (change_vector_analysis, dnbr_severity, irmad, make_scene_pair, ndvi,
                      otsu_threshold, bitemporal_features, train_change_classifier)


def test_ndvi_range():
    v = ndvi(np.array([0.4, 0.1]), np.array([0.05, 0.1]))
    assert v[0] > 0.7 and abs(v[1]) < 1e-6


def test_dnbr_classes():
    d, cls = dnbr_severity(np.array([0.6, 0.5]), np.array([-0.3, 0.5]))
    assert cls[0] == 5 and cls[1] == 1


def test_otsu_bimodal():
    x = np.r_[np.random.default_rng(0).normal(0, 1, 1000), np.random.default_rng(1).normal(10, 1, 1000)]
    assert 3 < otsu_threshold(x) < 7


def test_cva_and_irmad_detect_change():
    a, b, truth = make_scene_pair(80, 80, seed=1)
    mag, _ = change_vector_analysis(a, b)
    m = mag > otsu_threshold(mag)
    assert (m & (truth > 0)).sum() / (truth > 0).sum() > 0.6
    r = irmad(a, b)
    assert r["chi2"][truth > 0].mean() > 5 * r["chi2"][truth == 0].mean()
    # robust calibration: unchanged pixels follow ~chi2(p), mean ~= number of bands
    assert 4 < r["chi2"][truth == 0].mean() < 8
    assert ((r["p_change"] > 0.99) & (truth > 0)).sum() / (truth > 0).sum() > 0.95
    assert np.all(np.diff(r["rho"]) >= -1e-9)


def test_irmad_invariant_to_linear_gain():
    a, b, _ = make_scene_pair(60, 60, seed=2, gain=1.0, offset=0.0)
    r1 = irmad(a, b)
    r2 = irmad(a, 1.5 * b + 0.05)
    assert np.allclose(r1["rho"], r2["rho"], atol=1e-3)


def test_classifier():
    a, b, truth = make_scene_pair(80, 80, seed=3)
    F, names = bitemporal_features(a, b)
    assert F.shape[1] == len(names)
    _, rep = train_change_classifier(F, truth.ravel(), sample_per_class=300, n_estimators=50)
    assert rep["kappa"] > 0.9
