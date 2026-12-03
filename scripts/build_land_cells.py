"""Rebuild ``src/satimg/data/land_cells.npy.gz``: every 0.1-degree cell of the planet
classed by :class:`~satimg.masks.land_mask.LandMask` as land (0), sea (1) or coast (2),
from 11 x 11 points spread over it (about 1 km apart). ``LandMask.covers`` reads it to
tell a footprint that is all land without testing points.

    uv run python scripts/build_land_cells.py

Takes about 15 CPU-minutes, spread over the machine's cores.
"""

import gzip
import os
from multiprocessing import Pool

import numpy

from satimg.masks.land_mask import CELL_DEGREES, COAST, LAND, SEA, LandMask

SAMPLES = 11
ROWS, COLS = round(180 / CELL_DEGREES), round(360 / CELL_DEGREES)
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "src", "satimg", "data")


def row(i) -> numpy.ndarray:
    """The classes of the cells in row ``i``, counted from the south pole."""
    offsets = (numpy.arange(SAMPLES) + 0.5) / SAMPLES * CELL_DEGREES
    lat = -90 + i * CELL_DEGREES + offsets
    lon = -180 + (numpy.arange(COLS)[:, None] * CELL_DEGREES + offsets).ravel()
    lon, lat = numpy.meshgrid(lon, lat)
    # (cell, its points)
    land = LandMask().contains(lat, lon).reshape(SAMPLES, COLS, SAMPLES).transpose(1, 0, 2).reshape(COLS, -1)
    return numpy.where(land.all(axis=1), LAND, numpy.where(land.any(axis=1), COAST, SEA)).astype(numpy.uint8)


def main():
    with Pool() as pool:
        cells = numpy.stack(pool.map(row, range(ROWS), chunksize=8))
    # mtime=0 keeps a rebuild from the same data byte-identical, so git sees no change
    with gzip.GzipFile(os.path.join(DATA_DIR, "land_cells.npy.gz"), "wb", mtime=0) as f:
        numpy.save(f, cells)


if __name__ == "__main__":
    main()
