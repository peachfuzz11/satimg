"""A synthetic Satellogic EarthView tile folder, laid out as
:class:`~satimg.products.satellogic.l1.satellogic_l1_connector.SatellogicL1Connector`
writes it: ``<id>_TOA.tif`` (``uint16`` R/G/B/NIR), ``<id>_VISUAL.tif``
(``uint8`` RGB), ``<id>_metadata.json`` (the STAC item) and optionally the
``_thumbnail.png`` -- real-sized (384 x 384, 1 m), a few hundred KB. Sea,
one bright 'ship' at :data:`SHIP`, an empty corner.
"""

from __future__ import annotations

import numpy
from rasterio.transform import from_origin

from tests import optical_fixture

NAME = "20220701_191118_SN27_11N_302226_4501997"
X0, Y0 = 302_226.0, 4_501_997.0
SIZE = 384
EPSG = 32611
SHIP = (200, 150)
SEA_DN, SHIP_DN = 600, 5000
SEA, BRIGHT = (30, 50, 70), (245, 245, 245)
BUCKET = "https://satellogic-earthview.s3.us-west-2.amazonaws.com/data"
PARTS = "zone=11N/region=302226_4501997/date=2022-07-01"

ITEM = {
    "type": "Feature",
    "id": NAME,
    "geometry": {"type": "Polygon", "coordinates": [[
        [-119.33435, 40.64179], [-119.33447, 40.64524], [-119.33901, 40.64515], [-119.33889, 40.64169],
        [-119.33435, 40.64179],
    ]]},
    "properties": {
        "datetime": "2022-07-01T19:11:18.753643+00:00",
        "gsd": 1.0,
        "platform": "newsat27",
        "license": "CC-BY-4.0",
        "grid:code": "11N-302226_4501997",
        "satl:altitude": 495.975,
        "satl:product_name": "L1",
        "view:azimuth": 98.53,
        "view:off_nadir": 19.0,
        "view:sun_azimuth": 145.47,
        "view:sun_elevation": 69.53,
    },
    "assets": {
        "preview": {"href": f"{BUCKET}/png/{PARTS}/{NAME}_preview.png"},
        "visual": {"href": f"{BUCKET}/tif/{PARTS}/{NAME}_VISUAL.tif"},
        "analytic": {"href": f"{BUCKET}/tif/{PARTS}/{NAME}_TOA.tif"},
        "thumbnail": {"href": f"{BUCKET}/png/{PARTS}/{NAME}_thumbnail.png"},
    },
    "links": [{"rel": "self", "href": f"{BUCKET}/json/{PARTS}/{NAME}_metadata.json"}],
}


def toa() -> numpy.ndarray:
    data = numpy.full((4, SIZE, SIZE), SEA_DN, dtype="uint16")
    data[:, SHIP[0] - 4: SHIP[0] + 5, SHIP[1] - 1: SHIP[1] + 2] = SHIP_DN
    data[:, :20, -20:] = 0
    return data


def visual() -> numpy.ndarray:
    data = numpy.empty((3, SIZE, SIZE), dtype="uint8")
    data[:] = numpy.array(SEA, dtype="uint8")[:, None, None]
    data[:, SHIP[0] - 4: SHIP[0] + 5, SHIP[1] - 1: SHIP[1] + 2] = numpy.array(BRIGHT)[:, None, None]
    data[:, :20, -20:] = 0
    return data


def build(parent, *, thumbnail: bool = False):
    """Write the tile folder under ``parent``; returns its path."""
    folder = parent / NAME
    folder.mkdir()
    grid = {"crs": f"EPSG:{EPSG}", "transform": from_origin(X0, Y0, 1.0, 1.0), "nodata": 0, "overviews": (2,)}
    optical_fixture.write_tif(folder / f"{NAME}_TOA.tif", toa(), **grid)
    optical_fixture.write_tif(folder / f"{NAME}_VISUAL.tif", visual(), **grid)
    optical_fixture.write_item(folder / f"{NAME}_metadata.json", ITEM)
    if thumbnail:
        optical_fixture.write_thumbnail(folder / f"{NAME}_thumbnail.png")
    return folder
