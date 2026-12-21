"""Cut a real Sentinel-1 SLC zip down to a test fixture: the manifest, every annotation (real geolocation grid, bursts,
orbit, valid samples), the thumbnail, and each measurement raster at its real size and data type but empty -- tiled,
deflate, sparse, so a few KB instead of 1.5-1.9 GB each. Like the GRD fixtures: real georeferencing and metadata, zeroed
pixels.

    python -I tests/minify_slc.py SRC.zip OUT_DIR

writes ``OUT_DIR/<product>.SAFE``. The committed fixture is ``S1D_IW_SLC__1SDV_20260531T235608_20260531T235643_003035_0053C3_3A1B.SAFE``,
three IW swaths of 11, 12 and 12 bursts, downloaded from the Copernicus Data Space.
"""

from __future__ import annotations

import os
import sys
import zipfile

import rasterio

KEEP = ("manifest.safe", "preview/thumbnail.png")


def minify(src: str, out_dir: str) -> str:
    with zipfile.ZipFile(src) as z:
        root = next(n.split("/")[0] for n in z.namelist() if n.endswith("manifest.safe"))
        out = os.path.join(out_dir, root)
        for name in z.namelist():
            rel = name[len(root) + 1:]
            top = rel.split("/")[0]
            if rel in KEEP or (top == "annotation" and rel.count("/") == 1 and rel.endswith(".xml")):
                os.makedirs(os.path.dirname(os.path.join(out, rel)), exist_ok=True)
                with z.open(name) as f, open(os.path.join(out, rel), "wb") as g:
                    g.write(f.read())
            elif top == "measurement" and rel.endswith(".tiff"):
                os.makedirs(os.path.join(out, "measurement"), exist_ok=True)
                with rasterio.open(f"/vsizip/{src}/{name}") as r:
                    profile = r.profile
                profile |= {"driver": "GTiff", "tiled": True, "blockxsize": 512, "blockysize": 512, "compress": "deflate", "SPARSE_OK": "TRUE"}
                profile.pop("interleave", None)
                with rasterio.open(os.path.join(out, rel), "w", **profile):
                    pass  # no block written: every pixel reads as zero
    return out


if __name__ == "__main__":
    print(minify(sys.argv[1], sys.argv[2]))
