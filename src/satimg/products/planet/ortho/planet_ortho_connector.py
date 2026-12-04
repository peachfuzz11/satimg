"""Planet open data: the Crisis Response Program's static STAC catalogue on
Source Cooperative. Anonymous, no account::

    connector = get_connector("planet-ortho")                  # visual only
    connector = get_connector("planet-ortho", analytic=True)   # + every band
    items = connector.search(geojson=aoi, start_datetime=t0, stop_datetime=t1)
    connector.download(items[0], "/data/scene.zip")

The catalogue is one sub-catalogue per disaster, named for it and holding
scenes from before and after, months apart -- so no branch can be skipped
by its date, and every search reads every item: several hundred small
files, a few seconds. Its mosaics (basemap quads, quarterly mosaics) are
left out: only scenes are listed.
"""

from __future__ import annotations

import json
import logging
import posixpath

from satimg.connectors.connector_utils import stream_to_zip
from satimg.connectors.static_stac_connector import StaticSTACConnector
from satimg.products.planet.ortho.planet_ortho_parsing import ANALYTIC, NAME

logger = logging.getLogger(__name__)

CATALOG = "https://data.source.coop/planet/disasterdata/catalog.json"


class PlanetOrthoConnector(StaticSTACConnector):
    """``analytic=True`` also downloads the analytic image (every band,
    ``uint16``) -- several times the visual's size: a Pelican scene's
    visual is ~0.7 GB, its pan-sharpened image ~4 GB."""

    CATALOG = CATALOG
    collection = "planet-ortho"

    def __init__(self, analytic: bool = False):
        self.analytic = analytic

    def _wanted(self, href: str) -> bool:
        """Scenes only -- not the mosaics beside them."""
        return NAME.match(posixpath.basename(href).removesuffix(".json")) is not None

    def _period(self, link: dict) -> None:
        """Never skip a branch: an event's name carries the disaster's date,
        and it holds scenes from months before it."""
        return None

    def download(self, item: dict, save_path: str) -> str:
        """Zip the visual image, the usable-data mask, the quick-look, the
        analytic image if asked for, and the item itself to ``save_path``, as
        ``<scene id>/<file>``."""
        name = item["id"]
        assets = item["assets"]
        keys = ["visual", "udm2", "thumbnail"]
        if self.analytic:
            keys += [key for key in ANALYTIC if key in assets][:1]
        members = {f"{name}/{name}.json": json.dumps(item).encode()}
        for key in keys:
            if key in assets:
                href = assets[key]["href"]
                members[f"{name}/{posixpath.basename(href)}"] = href
        logger.info("downloading %s -> %s", name, save_path)
        return stream_to_zip(self._get_session(), members, save_path)
