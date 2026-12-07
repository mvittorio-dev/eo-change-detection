# eo-change-detection

Change detection for pairs or series of Sentinel-2 and Landsat images: spectral indices, change vector analysis, IR-MAD and machine-learning classifiers, in a small Python package.

![CI](https://github.com/mvittorio-dev/eo-change-detection/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

![demo](docs/figures/change_detection_demo.png)

## Background

Comparing two satellite images of the same place is one of the most useful things remote sensing can do. Analysts use it to map wildfire burn scars, new construction, flooding, deforestation, mining expansion and damage after a disaster or a conflict. Most open tutorials stop at "subtract two NDVI images". Real images, however, differ in sun angle, atmosphere and sensor calibration. The methods here are meant to cope with that, and everything runs on a laptop.

## What's inside

| Module | Methods |
|---|---|
| `eochange.indices` | NDVI, NDWI, NBR, NDBI, dNBR burn-severity classes (USGS FIREMON thresholds) |
| `eochange.change` | Change Vector Analysis, IR-MAD (Nielsen 2007) with robust chi-square calibration, Otsu automatic thresholding |
| `eochange.classify` | Bi-temporal feature engineering (bands, differences, index deltas) + balanced random-forest change classifier with kappa reporting |
| `eochange.synthetic` | Synthetic scene pairs with known burn, construction and flood events, for teaching and testing |
| `eochange.io` | GeoTIFF read/write, free Sentinel-2 search on Microsoft Planetary Computer (STAC) |

IR-MAD is invariant to linear radiometric differences between dates, and a unit test proves it. You can compare images from different seasons or sensors without heavy pre-processing.

## Quick start

```bash
git clone https://github.com/mvittorio-dev/eo-change-detection
cd eo-change-detection
pip install -e ".[dev]"
python examples/demo.py      # writes outputs/change_detection_demo.png
pytest -q
```

```python
from eochange import irmad, otsu_threshold, change_vector_analysis
res = irmad(img_before, img_after)          # arrays shaped (bands, rows, cols)
change_mask = res["p_change"] > 0.99        # probability-of-change map
```

## Using real imagery

```bash
pip install -e ".[geo]"
```

```python
from eochange.io import search_sentinel2, read_stack
items = search_sentinel2([-122.2, 39.6, -121.4, 40.0], "2018-06-01/2018-10-31")  # Camp Fire area
# download/read bands B02,B03,B04,B08,B11,B12 for two dates, then call irmad(...)
```

Free sources: Sentinel-2 L2A (Copernicus / Planetary Computer), Landsat Collection 2 (USGS), Harmonized Landsat-Sentinel (NASA HLS).

## Use cases

- Wildfire burn-severity mapping and post-fire recovery
- Rapid damage and change assessment for humanitarian response (OSINT)
- Urban expansion and illegal construction monitoring
- Flood extent mapping, deforestation and mining surveillance for environmental enforcement

## Maps and GIS files

`python examples/gis_outputs.py` writes the results as standard GIS files and draws the map below. Copies are in [`docs/sample_outputs/`](docs/sample_outputs/) (synthetic Sentinel-2-like scene, 10 m pixels, placed in UTM zone 33N).

![map](docs/figures/change_map.png)

| File | Contents |
|---|---|
| [`change.tif`](docs/sample_outputs/change.tif) | bands: cva_magnitude, irmad_chi2, rf_class, dnbr |
| [`change_patches.gpkg`](docs/sample_outputs/change_patches.gpkg) | one polygon per changed patch from the random forest, with class and area |

GeoTIFFs are tiled and compressed with overviews, and every band is named. GeoPackages can hold several layers. Both open directly in ArcGIS Pro (drag into the map or Add Data), QGIS (Layer > Add Layer, or drag and drop) and GeoLibre, and in Python:

```python
import rasterio
with rasterio.open("docs/sample_outputs/change.tif") as src:
    print(src.crs, src.descriptions)
    band1 = src.read(1)
import geopandas as gpd
print(gpd.list_layers("docs/sample_outputs/change_patches.gpkg"))
gdf = gpd.read_file("docs/sample_outputs/change_patches.gpkg")
```

The writers are in `eochange.geoout` (`write_geotiff`, `write_vector`, `polygons_from_labels`) if you want the same outputs from your own data. They need `pip install ".[gis]"` (rasterio, geopandas, pyarrow).

## Learning with this repo

If you are studying change detection, this repo doubles as a course module: IR-MAD and CVA from first principles, preprocessing real Sentinel-2 and Landsat imagery, and validating a change map when ground truth is scarce. The questions and exercises are in [LEARNING.md](LEARNING.md), with answer sketches you can open after trying them. Corrections and better answers are welcome.

## References

- Nielsen, A. A. (2007). The regularized iteratively reweighted MAD method for change detection in multi- and hyperspectral data. *IEEE Transactions on Image Processing*, 16(2), 463–478. https://doi.org/10.1109/TIP.2006.888195
  Defines the iteratively reweighted MAD (IR-MAD) transform that `change.py` implements for no-change calibration and change scoring.
- Canty, M. J. (2019). *Image Analysis, Classification and Change Detection in Remote Sensing: With Algorithms for Python* (4th ed.). CRC Press. https://doi.org/10.1201/9780429464348
  Practical Python reference for IR-MAD, chi-square change statistics and radiometric normalisation; the closest textbook companion to this repo.
- Key, C. H., & Benson, N. C. (2006). Landscape assessment: Ground measure of severity, the Composite Burn Index; and remote sensing of severity, the Normalized Burn Ratio. In D. C. Lutes et al., *FIREMON: Fire Effects Monitoring and Inventory System* (Gen. Tech. Rep. RMRS-GTR-164-CD, pp. LA 1–51). USDA Forest Service, Rocky Mountain Research Station.
  Source of the Normalized Burn Ratio and the dNBR burn-severity approach used for the wildfire example in `indices.py`.
- Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 62–66. https://doi.org/10.1109/TSMC.1979.4310076
  The automatic threshold used to turn continuous change scores into a change/no-change map without hand-tuned cut-offs.

## Citation

See [`CITATION.cff`](CITATION.cff). MIT-licensed. Reuse it, teach with it and build on it.

---
Maintained by Michele Vittorio.
