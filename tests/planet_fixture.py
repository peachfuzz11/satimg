"""A small synthetic Planet ortho scene folder (a Pelican scene), laid out as
:class:`~satimg.products.planet.ortho.planet_ortho_connector.PlanetOrthoConnector`
writes it -- real scenes are GBs.

``20261124_155042_89_300a/``: ``.json`` (the STAC item, asset hrefs relative
as in the catalogue), ``_visual.tif`` (``uint8`` RGB + alpha, north-up UTM
17S), optionally ``_pansharpened.tif`` (``uint16``, six described bands) and
``_thumbnail.png``. Sea everywhere, one bright 'ship' at :data:`SHIP`, no
data (alpha 0, black) in one corner.
"""

from __future__ import annotations

import numpy
from rasterio.transform import from_origin

from tests import optical_fixture

NAME = "20261124_155042_89_300a"
COLLECTION = "post-event-pelican-2026-11-24"
HEIGHT, WIDTH = 256, 240
X0, Y0, SPACING = 609_148.5, 9_644_795.5, 0.5
EPSG = 32717
SHIP = (120, 90)
SEA, BRIGHT = (20, 40, 60), (240, 240, 230)
#: the pan-sharpened image's bands, as a Pelican's describe them
BANDS = ("blue", "green", "red", "nir", "rededge", "nir_narrow")
SEA_DN, SHIP_DN = 300, 9000

ITEM = {
    "type": "Feature",
    "id": NAME,
    "collection": COLLECTION,
    "geometry": {"type": "Polygon", "coordinates": [[
        [-80.0006, -3.2131], [-80.0175, -3.3013], [-79.9303, -3.3159], [-79.9134, -3.2279], [-80.0006, -3.2131],
    ]]},
    "properties": {
        "datetime": "2026-11-24T15:50:42.899530Z",
        "gsd": 0.57,
        "constellation": "pelican",
        "platform": "300a",
        "eo:cloud_cover": 2,
        "view:off_nadir": 12.1,
        "view:azimuth": 47.8,
        "view:sun_azimuth": 136.6,
        "view:sun_elevation": 64.7,
        "pl:item_type": "PelicanScene",
        "pl:pixel_resolution": 0.5,
        "pl:quality_category": "standard",
        "pl:strip_id": f"{NAME}_strip",
    },
    "assets": {
        "visual": {"href": f"./{NAME}_visual.tif", "roles": ["data", "visual"]},
        "udm2": {"href": f"./{NAME}_udm2.tif", "roles": ["data"]},
        "pansharpened": {"href": f"./{NAME}_pansharpened.tif", "roles": ["data"]},
        "thumbnail": {"href": f"./{NAME}_thumbnail.png", "roles": ["thumbnail"]},
    },
    "links": [{"rel": "self", "href": f"https://data.source.coop/planet/disasterdata/x/{NAME}/{NAME}.json"}],
}


def visual() -> numpy.ndarray:
    data = numpy.empty((4, HEIGHT, WIDTH), dtype="uint8")
    data[:3] = numpy.array(SEA, dtype="uint8")[:, None, None]
    data[3] = 255
    data[:3, SHIP[0] - 3: SHIP[0] + 4, SHIP[1] - 1: SHIP[1] + 2] = numpy.array(BRIGHT)[:, None, None]
    data[:, -30:, -30:] = 0
    return data


def pansharpened() -> numpy.ndarray:
    data = numpy.full((len(BANDS), HEIGHT, WIDTH), SEA_DN, dtype="uint16")
    data[:, SHIP[0] - 3: SHIP[0] + 4, SHIP[1] - 1: SHIP[1] + 2] = SHIP_DN
    data[:, -30:, -30:] = 0
    return data


def build(parent, *, analytic: bool = True, thumbnail: bool = False, item: dict | None = None):
    """Write the scene folder under ``parent``; returns its path."""
    folder = parent / NAME
    folder.mkdir()
    grid = {"crs": f"EPSG:{EPSG}", "transform": from_origin(X0, Y0, SPACING, SPACING), "overviews": (3, 9)}
    optical_fixture.write_tif(folder / f"{NAME}_visual.tif", visual(), **grid)
    if analytic:
        optical_fixture.write_tif(folder / f"{NAME}_pansharpened.tif", pansharpened(), nodata=0,
                                  descriptions=BANDS, **grid)
    if thumbnail:
        optical_fixture.write_thumbnail(folder / f"{NAME}_thumbnail.png")
    optical_fixture.write_item(folder / f"{NAME}.json", item or ITEM)
    return folder
