"""Cut a real open-data optical product (Vantor, Planet, Satellogic -- a
folder or zip as their connectors write it) down to a test fixture: every
GeoTIFF cropped to the same :data:`SIZE`-pixel square window at ``ROW0``,
``COL0`` -- real pixels, band descriptions, tags and nodata, rewritten
tiled with internal overviews (the source's factors that still fit) and in
the source's compression (Vantor's JPEG / YCbCr included) -- the STAC
item's geometry, bbox and ``proj:`` grid moved to the window, and the
quick-looks shrunk. Without ``ROW0`` / ``COL0`` the images are kept whole.

    uv run python -m tests.minify_optical SRC OUT_DIR [ROW0 COL0]

The committed fixtures, all downloaded with satimg's own connectors:

* ``B120001101250A10`` -- Vantor, Legion LG02, 2026-09-07, Nepal floods
  (post-event, mostly cloud): rows / cols :data:`VANTOR_WINDOW`, across the
  strip's edge, black outside it (~40 %).
* ``10300100D0965E00-031331120213`` -- Maxar ARD tile, WorldView-2,
  2022-04-20, Tampa (Hurricane Ian event, pre-event): rows / cols
  ``2048 8000``, across the tile's black edge at the top.
* ``20251103_132926_ssc1d3_0024`` -- Planet SkySat scene with its
  pan-sharpened image, 2025-11-03, Hurricane Melissa, Savanna-la-Mar,
  Jamaica: rows / cols :data:`PLANET_WINDOW`, the town at the scene's
  edge, black outside it (~40 %).
* ``20220701_191118_SN27_11N_302226_4501997`` -- Satellogic EarthView tile,
  2022-07-01, Nevada: whole (384 x 384, a tile is small already).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import zipfile

import numpy

SIZE = 512
VANTOR_WINDOW = (3_328, 26_240)
PLANET_WINDOW = (3_528, 0)
#: the longest side a shipped quick-look is kept at
THUMBNAIL_PX = 128


def _crop_tif(src_path: str, dst_path: str, window) -> None:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window

    with rasterio.open(src_path) as src:
        if window is None:
            shutil.copy(src_path, dst_path)
            return
        win = Window(window[1], window[0], SIZE, SIZE)
        data = src.read(window=win)
        profile = src.profile.copy()
        profile.pop("photometric", None)
        jpeg = "JPEG" in src.tags(ns="IMAGE_STRUCTURE").get("COMPRESSION", "")
        rgb = [c.name for c in src.colorinterp[:3]] == ["red", "green", "blue"]
        profile.update(
            driver="GTiff", width=SIZE, height=SIZE, transform=src.window_transform(win),
            tiled=True, blockxsize=256, blockysize=256,
            **({"compress": "jpeg", "photometric": "ycbcr", "jpeg_quality": 90} if jpeg else {"compress": "deflate"}),
            **({"photometric": "rgb"} if rgb and not jpeg else {}),
        )
        factors = [f for f in src.overviews(1) if SIZE // f >= 16]
        with rasterio.open(dst_path, "w", **profile) as dst:
            dst.write(data)
            dst.update_tags(**src.tags())
            for i in range(1, src.count + 1):
                if src.descriptions[i - 1]:
                    dst.set_band_description(i, src.descriptions[i - 1])
            if factors:
                dst.build_overviews(factors, Resampling.average)


def _window_item(item: dict, tif: str) -> dict:
    """``item`` with its geometry, bbox and assets' ``proj:`` grid set to
    the (cropped) raster ``tif``'s."""
    import rasterio
    from pyproj import Transformer

    with rasterio.open(tif) as src:
        transform, crs, (h, w) = src.transform, src.crs, src.shape
    to_lonlat = Transformer.from_crs(crs, 4326, always_xy=True)
    corners = [transform * (c, r) for c, r in ((0, 0), (w, 0), (w, h), (0, h), (0, 0))]
    ring = [list(to_lonlat.transform(x, y)) for x, y in corners]
    lons, lats = zip(*ring)
    item = json.loads(json.dumps(item))
    item["geometry"] = {"type": "Polygon", "coordinates": [ring]}
    item["bbox"] = [min(lons), min(lats), max(lons), max(lats)]
    for asset in item["assets"].values():
        if "proj:shape" in asset:
            asset["proj:shape"] = [h, w]
            asset["proj:transform"] = list(transform)[:6] + [0.0, 0.0, 1.0]
            xs, ys = zip(*corners)
            asset["proj:bbox"] = [min(xs), min(ys), max(xs), max(ys)]
    return item


def minify(src: str, out_dir: str, window=None) -> str:
    """Write the fixture of ``src`` (a product folder or zip) under
    ``out_dir``; returns its folder."""
    import PIL.Image

    with tempfile.TemporaryDirectory() as tmp:
        if zipfile.is_zipfile(src):
            with zipfile.ZipFile(src) as z:
                z.extractall(tmp)
            (name,) = os.listdir(tmp)
            folder = os.path.join(tmp, name)
        else:
            folder, name = src, os.path.basename(os.path.normpath(src))
        out = os.path.join(out_dir, name)
        os.makedirs(out, exist_ok=True)
        files = sorted(os.listdir(folder))
        tifs = [f for f in files if f.endswith(".tif")]
        for f in tifs:
            _crop_tif(os.path.join(folder, f), os.path.join(out, f), window)
        for f in files:
            if f.endswith((".png", ".jpg")):
                img = PIL.Image.open(os.path.join(folder, f))
                img.thumbnail((THUMBNAIL_PX, THUMBNAIL_PX))
                img.save(os.path.join(out, f))
            elif f.endswith(".json"):
                with open(os.path.join(folder, f)) as fh:
                    item = json.load(fh)
                if window is not None:
                    item = _window_item(item, os.path.join(out, tifs[0]))
                with open(os.path.join(out, f), "w") as fh:
                    json.dump(item, fh, indent=1)
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    minify(args[0], args[1], (int(args[2]), int(args[3])) if len(args) == 4 else None)
