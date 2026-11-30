"""Supervised change classification from bi-temporal stacks."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, cohen_kappa_score
from sklearn.model_selection import train_test_split

from .indices import ndvi, nbr, ndwi, ndbi


def bitemporal_features(img1, img2, bands=("blue", "green", "red", "nir", "swir1", "swir2")):
    """Stack date-1, date-2, differences and index deltas into (n_pixels, n_features)."""
    b = {name: i for i, name in enumerate(bands)}
    feats, names = [], []
    for tag, img in (("t1", img1), ("t2", img2)):
        for name, i in b.items():
            feats.append(img[i]); names.append(f"{tag}_{name}")
    for name, i in b.items():
        feats.append(img2[i] - img1[i]); names.append(f"d_{name}")
    for fn, args, label in (
        (ndvi, ("nir", "red"), "ndvi"), (nbr, ("nir", "swir2"), "nbr"),
        (ndwi, ("green", "nir"), "ndwi"), (ndbi, ("swir1", "nir"), "ndbi"),
    ):
        i1 = fn(*(img1[b[a]] for a in args))
        i2 = fn(*(img2[b[a]] for a in args))
        feats += [i1, i2, i2 - i1]; names += [f"t1_{label}", f"t2_{label}", f"d_{label}"]
    F = np.stack([f.ravel() for f in feats], axis=1)
    return F, names


def train_change_classifier(F, labels, sample_per_class=2000, random_state=0, **rf_kwargs):
    """Train a balanced random forest on labelled pixels.

    ``labels`` is a flat int array; use -1 for unlabelled pixels.
    Returns (model, report_dict) with held-out accuracy metrics and kappa.
    """
    rng = np.random.default_rng(random_state)
    idx = []
    for k in np.unique(labels[labels >= 0]):
        pool = np.flatnonzero(labels == k)
        idx.append(rng.choice(pool, min(sample_per_class, pool.size), replace=False))
    idx = np.concatenate(idx)
    Xtr, Xte, ytr, yte = train_test_split(F[idx], labels[idx], test_size=0.3,
                                          stratify=labels[idx], random_state=random_state)
    params = dict(n_estimators=200, n_jobs=-1, random_state=random_state)
    params.update(rf_kwargs)
    model = RandomForestClassifier(**params).fit(Xtr, ytr)
    pred = model.predict(Xte)
    report = classification_report(yte, pred, output_dict=True, zero_division=0)
    report["kappa"] = cohen_kappa_score(yte, pred)
    return model, report
