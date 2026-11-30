"""End-to-end demo: indices, burn severity, CVA, IR-MAD and supervised change mapping.

    python examples/demo.py            # full run, figures in outputs/
    python examples/demo.py --quick    # small scene (CI)
"""
import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eochange import (bitemporal_features, change_vector_analysis, dnbr_severity, irmad,
                      make_scene_pair, nbr, otsu_threshold, train_change_classifier)
from eochange.synthetic import CHANGE_LABELS

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
size = 80 if args.quick else 240
out = pathlib.Path("outputs"); out.mkdir(exist_ok=True)

img1, img2, truth = make_scene_pair(size, size, seed=7)
changed = truth > 0

mag, _ = change_vector_analysis(img1, img2)
cva_mask = mag > otsu_threshold(mag)
res = irmad(img1, img2)
mad_mask = res["p_change"] > 0.99
_, severity = dnbr_severity(nbr(img1[3], img1[5]), nbr(img2[3], img2[5]))

def f1(pred):
    tp = (pred & changed).sum(); fp = (pred & ~changed).sum(); fn = (~pred & changed).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1)

F, names = bitemporal_features(img1, img2)
labels = truth.ravel().copy()
model, report = train_change_classifier(F, labels, sample_per_class=500 if args.quick else 2000)
rf_map = model.predict(F).reshape(truth.shape)

print(f"CVA+Otsu   F1 = {f1(cva_mask):.3f}")
print(f"IR-MAD     F1 = {f1(mad_mask):.3f}  (iterations={res['iterations']})")
print(f"RandomForest kappa = {report['kappa']:.3f}")

rgb = lambda im: np.clip(im[[2, 1, 0]].transpose(1, 2, 0) * 4, 0, 1)
fig, ax = plt.subplots(2, 3, figsize=(12, 8))
panels = [(rgb(img1), "Date 1 (true colour)"), (rgb(img2), "Date 2 (true colour)"),
          (truth, "Ground-truth change"), (mag, "CVA magnitude"),
          (np.log1p(res["chi2"]), "IR-MAD chi-square (log)"), (rf_map, "Random-forest change classes")]
for a, (im, title) in zip(ax.ravel(), panels):
    a.imshow(im, cmap=None if im.ndim == 3 else "viridis"); a.set_title(title); a.axis("off")
fig.suptitle("Bi-temporal change detection — " + ", ".join(f"{k}={v}" for k, v in CHANGE_LABELS.items()))
fig.tight_layout(); fig.savefig(out / "change_detection_demo.png", dpi=120)
print("saved", out / "change_detection_demo.png")
