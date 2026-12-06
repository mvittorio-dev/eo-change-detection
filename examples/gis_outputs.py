"""Write the change-detection results as GIS files and draw a map.

    python examples/gis_outputs.py            # files in docs/sample_outputs, map in docs/figures
    python examples/gis_outputs.py --quick    # small run into a temp folder

Outputs (synthetic Sentinel-2-like scene, 10 m pixels, placed in UTM zone 33N):
  date1.tif, date2.tif   6-band reflectance x 10000 as uint16 (B2, B3, B4, B8, B11, B12)
  change.tif             bands: cva_magnitude, irmad_chi2, rf_class, dnbr
  change_patches.gpkg    one polygon per changed patch from the random forest, with class and area
"""
import argparse
import pathlib
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="small run into a temp folder (CI)")
args = ap.parse_args()
ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = pathlib.Path(tempfile.mkdtemp()) if args.quick else ROOT / "docs" / "sample_outputs"
FIG = OUT if args.quick else ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
TAGS = {"synthetic": "true", "source": ROOT.name, "note": "synthetic demo data with a made-up location"}

from eochange import (bitemporal_features, change_vector_analysis, dnbr_severity, irmad,
                      make_scene_pair, nbr, train_change_classifier)
from eochange.geoout import grid_transform, map_panel, polygons_from_labels, write_geotiff, write_vector
from eochange.synthetic import CHANGE_LABELS

CRS, X0, Y0, PIX = "EPSG:32633", 400_000.0, 5_000_000.0, 10.0
size = 80 if args.quick else 240
img1, img2, truth = make_scene_pair(size, size, seed=7)
mag, _ = change_vector_analysis(img1, img2)
res = irmad(img1, img2)
dnbr, _ = dnbr_severity(nbr(img1[3], img1[5]), nbr(img2[3], img2[5]))
F, _ = bitemporal_features(img1, img2)
model, _ = train_change_classifier(F, truth.ravel(), sample_per_class=500 if args.quick else 2000)
rf = model.predict(F).reshape(truth.shape)

T = grid_transform(X0, Y0, PIX)
bands = ["B2", "B3", "B4", "B8", "B11", "B12"]
S2 = lambda im: np.clip(np.round(im * 10000), 0, 65535).astype("uint16")   # Sentinel-2 L2A style integers
write_geotiff(OUT / "date1.tif", S2(img1), T, CRS, band_names=bands, tags=TAGS | {"scale_factor": 0.0001})
write_geotiff(OUT / "date2.tif", S2(img2), T, CRS, band_names=bands, tags=TAGS | {"scale_factor": 0.0001})
write_geotiff(OUT / "change.tif", np.stack([mag, res["chi2"], rf, dnbr]).astype("float32"), T, CRS,
              band_names=["cva_magnitude", "irmad_chi2", "rf_class", "dnbr"], tags=TAGS | {
                  "rf_class_codes": str(CHANGE_LABELS)})
patches = polygons_from_labels(rf, T, CRS, CHANGE_LABELS, min_pixels=4)
write_vector(patches, OUT / "change_patches.gpkg", "change_patches")
print(patches.groupby("class").agg(patches=("class", "size"), hectares=("area_m2", lambda a: a.sum() / 1e4)).round(1))

colors = {"burn scar": "#d62728", "new construction": "#ff7f0e", "flooding": "#1f77b4"}
rgb = lambda im: np.clip(im[[2, 1, 0]].transpose(1, 2, 0) * 4, 0, 1)
fig, ax = plt.subplots(1, 3, figsize=(16, 5.4))
ext = (X0 / 1000, (X0 + size * PIX) / 1000, (Y0 - size * PIX) / 1000, Y0 / 1000)
ax[0].imshow(rgb(img1), extent=ext); ax[0].set_title("Date 1 (true colour)")
ax[1].imshow(rgb(img2), extent=ext); ax[1].set_title("Date 2 with mapped change patches")
for cls, g in patches.groupby("class"):
    g.affine_transform([1e-3, 0, 0, 1e-3, 0, 0]).boundary.plot(ax=ax[1], color=colors.get(cls, "w"), lw=1.2, label=cls)
ax[1].legend(loc="lower left", fontsize=8)
map_panel(ax[2], np.log1p(res["chi2"]), T, "IR-MAD change statistic (log chi-square)", "viridis", "log(1+chi²)")
for a in ax[:2]:
    a.set_xlabel("easting (km)"); a.set_ylabel("northing (km)")
fig.suptitle("Synthetic Sentinel-2 scene, UTM 33N, 10 m pixels", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "change_map.png", dpi=120)
print("wrote", sorted(p.name for p in OUT.iterdir()))
