# Learning with eo-change-detection

These are the questions and exercises I use when teaching with this repo. They are meant for students, but anyone learning change detection is welcome to use them. Each question points to the part of the code where the idea lives. The answer sketches are short and deliberately incomplete: try the question first, then open them. If you find a better answer or a mistake, please open an issue or a pull request.

**Before you start:** `pip install -e ".[dev]"`, then run `python examples/demo.py --quick`. Everything below works on the synthetic scene pair in `eochange.synthetic`, so you do not need to download imagery.

**Levels:** ● foundations · ●● working with the code · ●●● open-ended

---

## 1. Algorithms and mathematics

### 1.1 ● How does IR-MAD find change, and why is it better than differencing?

Explain the mathematical principles behind IR-MAD (iteratively reweighted Multivariate Alteration Detection). How does it identify changes between two images, and why might it be preferable to simple image differencing?

*Look at:* `irmad()` in [`src/eochange/change.py`](src/eochange/change.py).

<details><summary>Answer sketch</summary>

- **Canonical correlation analysis.** MAD finds linear combinations of the bands, `U = aᵀX` for date 1 and `V = bᵀY` for date 2, that are as correlated as possible across all pixels. The solution is a generalised eigenproblem. In the code it is `linalg.eigh(Sxy @ Syy_inv @ Sxy.T, Sxx)`, and the eigenvalues are the squared canonical correlations ρ².
- **MAD variates.** The differences `U − V` are the MAD variates. They are uncorrelated with each other, and for no-change pixels each has variance 2(1 − ρ).
- **Change statistic.** The sum of the squared, standardised MAD variates is approximately chi-square with *p* degrees of freedom (one per band) for no-change pixels. Large values mean change.
- **Iterative reweighting (the "IR").** Each pixel is weighted by its probability of *no* change, `w = 1 − chi2.cdf(chi2, p)`, and the correlations are recomputed. The statistics converge towards the no-change background, so large changes stop distorting them.
- **Why not plain differencing.** Differencing assumes both images are on the same radiometric scale. IR-MAD is invariant to linear transformations of each date: a different gain or offset from the sensor, atmosphere or sun angle cancels out. `make_scene_pair(gain=1.1, offset=0.01)` simulates exactly this, and CVA (the magnitude of the difference) suffers from it while IR-MAD does not.
- **Limits.** It handles linear differences only. It needs a majority of unchanged pixels. It gives a change *magnitude*, not the *type* of change.
</details>

### 1.2 ● What does the final "robust calibration" step at the end of `irmad()` fix?

<details><summary>Answer sketch</summary>

The reweighting gives most weight to pixels with small MAD values. That shrinks the weighted variance estimate, so the chi-square statistic comes out too large and too many pixels look changed. The code re-estimates the spread of each MAD variate with the median absolute deviation (scaled by 1.4826 so it matches a standard deviation under normality). That estimate stays valid as long as fewer than half the pixels changed. Check this by comparing the share of `p_change > 0.99` with and without the final step on a scene where you know the true changed fraction.
</details>

### 1.3 ● Change Vector Analysis gives a magnitude and a direction. What does the direction tell you that the magnitude cannot?

*Look at:* `change_vector_analysis()`.

<details><summary>Answer sketch</summary>

The magnitude says *how much* the spectrum moved. The direction says *which way*. In the plane of two bands (for example red and NIR), vegetation loss and vegetation gain move in opposite directions. So does flooding, which lowers NIR sharply, compared with construction, which raises the visible bands. The repo's direction uses the first two bands of the stack. A better choice for most problems is red against NIR, or an index pair such as NDVI against NBR.
</details>

### 1.4 ● Why does Otsu's method work here, and when will it fail?

*Look at:* `otsu_threshold()`.

<details><summary>Answer sketch</summary>

Otsu chooses the threshold that maximises the variance *between* the two classes, which is the same as minimising the variance within each class. It works when the histogram of the change score has two reasonably separated modes. It fails when change is rare (under about 1-2% of pixels, so the "change" mode is invisible), when there are several kinds of change at different magnitudes, and when the histogram is unimodal and heavy-tailed. Then a statistical threshold, such as the chi-square probability from IR-MAD, is safer.
</details>

---

## 2. Preprocessing real imagery

### 2.1 ● How do you make Sentinel-2 and Landsat measurements comparable?

Discuss atmospheric correction, cloud masking, spatial resolution and co-registration.

*Look at:* `search_sentinel2()` and `read_stack()` in [`src/eochange/io.py`](src/eochange/io.py), and the "Using real imagery" section of the README.

<details><summary>Answer sketch</summary>

- **Atmospheric correction.** Use surface reflectance (Sentinel-2 L2A, Landsat Collection 2 Level-2), not top-of-atmosphere values. Better still, use NASA HLS, which already harmonises the two sensors (BRDF normalisation and spectral bandpass adjustment).
- **Cloud and shadow masking.** Use the scene classification layer (SCL) for Sentinel-2 and QA_PIXEL for Landsat, and buffer clouds by a few pixels. A cloud missed on one date is the most common false "change".
- **Resolution.** Resample to a common grid. Use nearest neighbour or averaging for reflectance, and nearest neighbour for categorical layers. Never upsample 30 m Landsat to 10 m and then claim 10 m change.
- **Co-registration.** Misregistration of even half a pixel creates bright "change" along every edge. Check with tie points or phase correlation, and aim for under 0.3 pixels.
- **Same season.** Compare acquisitions from the same time of year, or phenology becomes "change".
- **Spectral bandpass.** Sentinel-2 B8A is closer to Landsat's NIR than B8 is. If you mix sensors, map the bands deliberately.
</details>

### 2.2 ●● Show that radiometric differences hurt differencing but not IR-MAD

```python
from eochange import make_scene_pair, change_vector_analysis, otsu_threshold, irmad
import numpy as np

def f1(pred, truth):
    tp = (pred & truth).sum(); fp = (pred & ~truth).sum(); fn = (~pred & truth).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1)

for gain in (1.0, 1.1, 1.3, 1.6):
    a, b, lab = make_scene_pair(120, 120, seed=3, gain=gain)
    truth = lab > 0
    mag, _ = change_vector_analysis(a, b)
    print(gain, "CVA", round(f1(mag > otsu_threshold(mag), truth), 3),
          "IR-MAD", round(f1(irmad(a, b)["p_change"] > 0.99, truth), 3))
```

Explain the pattern you see. Then add noise (`noise=0.03`) and repeat. Which method is more sensitive to noise, and why?

---

## 3. Validation

### 3.1 ● How do you evaluate a change map when ground truth is scarce?

Explain false positives, false negatives, precision, recall and spatial validation.

<details><summary>Answer sketch</summary>

- **The errors.** A *false positive* is change reported where none happened: clouds, shadows, misregistration, phenology. A *false negative* is real change that was missed: small, subtle or partly cloud-covered.
- **The metrics.** Precision is TP / (TP + FP), which asks "when the map says change, is it right?" Recall is TP / (TP + FN), which asks "of the real change, how much did we find?" F1 balances the two. Overall accuracy is misleading when change is rare: a map with no change at all scores 98% if 2% of the area changed.
- **With little ground truth.** Use stratified random sampling: draw separate samples from the mapped-change and mapped-no-change strata and label them from high-resolution imagery. Then estimate area-adjusted accuracy and the area of change with confidence intervals (Olofsson et al. 2014 is the standard reference for this "good practice").
- **Spatial validation.** Validation pixels next to training pixels are nearly copies of them. Keep validation in separate blocks or regions.
</details>

### 3.2 ●● Why is the random forest's kappa optimistic?

`train_change_classifier()` splits labelled *pixels* at random into training and test sets.

1. Run the demo and note the kappa.
2. Write a version that trains on the left half of the scene and tests on the right half.
3. Compare the scores and explain the difference using spatial autocorrelation.

<details><summary>Hint</summary>

Neighbouring pixels in the same burn scar are almost identical. With a random split, the test set is full of near-duplicates of training pixels. A block or half-scene split measures how the model does on a *new* patch of change, which is what you care about in practice.
</details>

### 3.3 ●● Burn severity

`dnbr_severity()` uses the FIREMON thresholds (Key & Benson, 2006). Compute dNBR for the synthetic burn scars and map the severity classes. Why do these thresholds need local calibration, ideally against Composite Burn Index plots, before they are used in a new ecosystem?

---

## 4. Going further

- ●●● Replace the RGB composite in the demo with a **false-colour** composite (SWIR2, NIR, red). Which kinds of change become easier to see, and why?
- ●●● Add a **post-classification comparison** (classify each date separately, then compare). Show how classification errors compound: if each date is 90% accurate, how accurate can the change map be at best?
- ●●● Use `search_sentinel2()` on a real event you know (a fire, a flood, a new neighbourhood). Run IR-MAD, threshold it, and write the result with `geoout.write_geotiff()` so you can check it in QGIS against high-resolution imagery.
- ●●● **Ethics and OSINT.** Change maps are used in humanitarian and conflict monitoring. What would you need to verify before publishing a claim such as "village X was destroyed" from a change map alone?

## Further reading

The references in the [README](README.md#references): Nielsen (2007) for IR-MAD, Canty (2019) for a Python-based textbook treatment, Key & Benson (2006) for burn severity, and Otsu (1979). For accuracy assessment of change maps: Olofsson, P., Foody, G. M., Herold, M., Stehman, S. V., Woodcock, C. E., & Wulder, M. A. (2014). Good practices for estimating area and assessing accuracy of land change. *Remote Sensing of Environment*, 148, 42-57. https://doi.org/10.1016/j.rse.2014.02.015
