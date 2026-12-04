"""Writing the small cloud-optimised GeoTIFFs and STAC items the open-data
optical fixtures (Vantor, Planet, Satellogic) are made of."""

from __future__ import annotations

import json

import numpy


def write_tif(path, data: numpy.ndarray, *, crs: str, transform, overviews=(2, 4), nodata=None, descriptions=None):
    """``data`` (band, y, x) as a tiled GeoTIFF with ``overviews``."""
    import rasterio
    from rasterio.enums import Resampling

    with rasterio.open(
        path, "w", driver="GTiff", width=data.shape[2], height=data.shape[1], count=data.shape[0],
        dtype=data.dtype, crs=crs, transform=transform, nodata=nodata,
        tiled=True, blockxsize=128, blockysize=128,
    ) as dst:
        dst.write(data)
        if descriptions:
            for i, d in enumerate(descriptions, 1):
                dst.set_band_description(i, d)
        dst.build_overviews(list(overviews), Resampling.average)


def write_item(path, item: dict) -> None:
    path.write_text(json.dumps(item))


def write_thumbnail(path, value: int = 77) -> None:
    import PIL.Image

    PIL.Image.new("RGB", (64, 32), (value, value, value)).save(path)
