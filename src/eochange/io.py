"""Optional real-data I/O. Requires the ``geo`` extra: ``pip install -e .[geo]``."""


def read_stack(paths):
    """Read single-band GeoTIFFs into a (bands, rows, cols) array + profile."""
    import numpy as np
    import rasterio
    arrays, profile = [], None
    for p in paths:
        with rasterio.open(p) as src:
            arrays.append(src.read(1).astype("float32"))
            profile = profile or src.profile
    return np.stack(arrays), profile


def write_raster(path, array, profile, dtype="float32"):
    import rasterio
    arr = array if array.ndim == 3 else array[None]
    prof = dict(profile, count=arr.shape[0], dtype=dtype, compress="deflate")
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr.astype(dtype))


def search_sentinel2(bbox, date_range, max_cloud=10, limit=10):
    """Search Sentinel-2 L2A on Microsoft Planetary Computer (free, no key needed).

    >>> items = search_sentinel2([-72.8, 41.2, -72.6, 41.4], "2024-06-01/2024-08-31")
    Each item's ``assets['B04'].href`` is a signed Cloud-Optimised GeoTIFF URL.
    """
    import planetary_computer
    import pystac_client
    cat = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace)
    search = cat.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=date_range,
                        query={"eo:cloud_cover": {"lt": max_cloud}}, limit=limit)
    return list(search.items())
