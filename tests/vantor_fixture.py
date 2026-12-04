"""A small synthetic Vantor visual product folder, laid out as
:class:`~satimg.products.vantor.visual.vantor_visual_connector.VantorVisualConnector`
writes it -- real strips are hundreds of MB.

``B040001101034010/``: ``.tif`` (``uint8`` RGB, north-up EPSG:4326, with
overviews, JPEG-free), ``.json`` (the STAC item), optionally the ``.jpg``
quick-look. Grey ground, one white 'ship' at :data:`SHIP`, and a black
corner where the strip leaves the grid.
"""

from __future__ import annotations

import numpy
from rasterio.transform import from_origin

from tests import optical_fixture

NAME = "B040001101034010"
EVENT = "Tibet-Earthquake-Oct-2026"
BUCKET = f"https://vantor-opendata.s3.amazonaws.com/events/{EVENT}"
HEIGHT, WIDTH = 240, 200
LON0, LAT0, STEP = 92.06, 31.57, 3e-6
SHIP = (100, 120)
GROUND, BRIGHT = (90, 100, 80), (250, 250, 250)

ITEM = {
    "type": "Feature",
    "id": NAME,
    "collection": EVENT,
    "license": "CC-BY-NC-4.0",
    "geometry": {"type": "Polygon", "coordinates": [[
        [LON0, LAT0], [LON0 + WIDTH * STEP, LAT0], [LON0 + WIDTH * STEP, LAT0 - HEIGHT * STEP],
        [LON0, LAT0 - HEIGHT * STEP], [LON0, LAT0],
    ]]},
    "properties": {
        "title": f"[POST] Vantor WV03 Image {NAME}",
        "datetime": "2026-10-28T04:41:54.901073Z",
        "vehicle_name": "WV03",
        "constellation": "maxar",
        "pan_gsd": 0.31,
        "multispectral_gsd": 1.23,
        "view:off_nadir": 5.89,
        "view:azimuth": 348.16,
        "view:sun_azimuth": 161.92,
        "view:sun_elevation": 43.64,
        "eo:cloud_cover": 0,
        "scan_direction": "Forward",
        "phase": "post",
        "ingestion_datetime": "2026-10-28T06:10:33.934769788Z",
    },
    "assets": {
        "visual": {"href": f"{BUCKET}/{NAME}.tif", "roles": ["visual"]},
        "thumbnail": {"href": f"{BUCKET}/{NAME}.jpg", "roles": ["thumbnail"]},
    },
    "links": [{"rel": "self", "href": f"{BUCKET}/{NAME}.json"}],
}


def image() -> numpy.ndarray:
    data = numpy.empty((3, HEIGHT, WIDTH), dtype="uint8")
    data[:] = numpy.array(GROUND, dtype="uint8")[:, None, None]
    data[:, SHIP[0] - 2: SHIP[0] + 3, SHIP[1] - 1: SHIP[1] + 2] = numpy.array(BRIGHT)[:, None, None]
    data[:, :40, :40] = 0
    return data


def build(parent, *, thumbnail: bool = False):
    """Write the product folder under ``parent``; returns its path."""
    folder = parent / NAME
    folder.mkdir()
    optical_fixture.write_tif(folder / f"{NAME}.tif", image(), crs="EPSG:4326",
                              transform=from_origin(LON0, LAT0, STEP, STEP))
    optical_fixture.write_item(folder / f"{NAME}.json", ITEM)
    if thumbnail:
        optical_fixture.write_thumbnail(folder / f"{NAME}.jpg")
    return folder
