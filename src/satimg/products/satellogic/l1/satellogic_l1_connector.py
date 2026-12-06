"""Satellogic EarthView: the static STAC catalogue of the public
``satellogic-earthview`` bucket on AWS. Anonymous, no account::

    connector = get_connector("satellogic-l1")
    items = connector.search(geojson=aoi, start_datetime=t0, stop_datetime=t1)
    connector.download(items[0], "/data/tile.zip")

The catalogue branches by year, month and day, and a day lists tens of
thousands of 384 m tiles -- but a tile's id carries its UTM zone and corner,
so ``search`` keeps only the tiles near the search area before fetching any
item. Give it a time range: each day's list is several MB, and without one
``search`` reads all of them.
"""

from __future__ import annotations

import json
import logging
import posixpath

from satimg.connectors.connector_utils import stream_to_zip
from satimg.connectors.static_stac_connector import StaticSTACConnector
from satimg.products.satellogic.l1.satellogic_l1_parsing import footprint_from_name

logger = logging.getLogger(__name__)

BUCKET = "https://satellogic-earthview.s3.us-west-2.amazonaws.com"


class SatellogicL1Connector(StaticSTACConnector):
    CATALOG = BUCKET + "/stac/catalog.json"
    collection = "satellogic-l1"

    def _footprint(self, href: str):
        """The tile's area, from the id its item's file name starts with."""
        return footprint_from_name(posixpath.basename(href))

    def _item_id(self, href: str) -> str | None:
        """The tile's id: its item's file name, ``<id>_metadata.json``."""
        name = posixpath.basename(href).removesuffix("_metadata.json")
        return name if footprint_from_name(name) is not None else None

    def download(self, item: dict, save_path: str) -> str:
        """Zip the TOA and visual images, the quick-look and the item itself
        to ``save_path``, as ``<tile id>/<file>`` -- a few hundred KB."""
        name = item["id"]
        members = {f"{name}/{name}_metadata.json": json.dumps(item).encode()}
        for key in ("analytic", "visual", "thumbnail"):
            if key in item["assets"]:
                href = item["assets"][key]["href"]
                members[f"{name}/{posixpath.basename(href)}"] = href
        logger.info("downloading %s -> %s", name, save_path)
        return stream_to_zip(self._get_session(), members, save_path)
