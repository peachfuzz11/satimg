"""Vantor (formerly Maxar) open data: the static STAC catalogue of the
public ``vantor-opendata`` bucket. Anonymous, no account::

    connector = get_connector("vantor-visual")
    items = connector.search(geojson=aoi, start_datetime=t0, stop_datetime=t1)
    connector.download(items[0], "/data/strip.zip")

The catalogue is one collection per disaster, named for it
(``Tibet-Earthquake-Oct-2026``) and holding images from before and after,
some years apart -- so no branch can be skipped by its date, and every
search reads every item: a few hundred small files, a few seconds.
"""

from __future__ import annotations

import json
import logging
import posixpath

from satimg.connectors.connector_utils import stream_to_zip
from satimg.connectors.static_stac_connector import StaticSTACConnector

logger = logging.getLogger(__name__)

BUCKET = "https://vantor-opendata.s3.amazonaws.com"


class VantorVisualConnector(StaticSTACConnector):
    CATALOG = BUCKET + "/events/catalog.json"
    collection = "vantor-visual"

    def _period(self, link: dict) -> None:
        """Never skip an event: its name's date is the disaster's, and it
        holds images from long before it."""
        return None

    def download(self, item: dict, save_path: str) -> str:
        """Zip the visual image (hundreds of MB for a whole strip), its
        quick-look and the item itself to ``save_path``, as
        ``<collect id>/<file>``."""
        name = item["id"]
        members = {f"{name}/{name}.json": json.dumps(item).encode()}
        for key in ("visual", "thumbnail"):
            if key in item["assets"]:
                href = item["assets"][key]["href"]
                members[f"{name}/{posixpath.basename(href)}"] = href
        logger.info("downloading %s -> %s", name, save_path)
        return stream_to_zip(self._get_session(), members, save_path)
