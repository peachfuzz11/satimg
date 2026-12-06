"""Maxar open data: the static STAC catalogue of the public
``maxar-opendata`` bucket -- Vantor's Open Data Program from before Maxar
became Vantor, events of 2015-2025 (Vantor's own catalogue starts in 2025).
Anonymous, no account::

    connector = get_connector("maxar-visual")
    items = connector.search(geojson=aoi, start_datetime=t0, stop_datetime=t1)
    connector.download(items[0], "/data/tile.zip")

The images are the same as Vantor's, cut into Maxar's "ARD" tiles: 5 km
squares (and 156.25 m of overlap) on a UTM grid, each acquisition one item
per tile. An item's URL, ``.../ard/<zone>/<quadkey>/<date>/<collect id>.json``,
gives its tile and its day, so ``search`` skips the items outside its area
and time range before fetching any; it still reads every event's and
acquisition's catalogue, about 1,200 small files (~20-30 s). Tile ids hold
slashes (``17/031331120231/1050010038C4D100``), so search results carry
``<collect id>-<quadkey>`` instead, the name of the product folder a
download writes; :class:`~satimg.products.vantor.visual.vantor_visual.VantorVisual`
opens it.
"""

from __future__ import annotations

import datetime
import re

from satimg.products.vantor.visual.vantor_visual_connector import VantorVisualConnector
from satimg.products.vantor.visual.vantor_visual_parsing import tile_footprint

BUCKET = "https://maxar-opendata.s3.amazonaws.com"
#: every event collection's licence (the items carry none)
LICENSE = "CC-BY-NC-4.0"

#: an ARD tile item's URL
ITEM = re.compile(r"/(?P<zone>\d{1,2})/(?P<quadkey>[0-3]{12})/(?P<date>\d{4}-\d{2}-\d{2})/(?P<collect>[0-9A-F]{16})\.json$")


class MaxarVisualConnector(VantorVisualConnector):
    CATALOG = BUCKET + "/events/catalog.json"
    collection = "maxar-visual"

    def _wanted(self, href: str) -> bool:
        """Tiles only."""
        return ITEM.search(href) is not None

    def _footprint(self, href: str):
        """The tile's square, from its UTM zone and quadkey."""
        m = ITEM.search(href)
        return tile_footprint(int(m["zone"]), m["quadkey"])

    def _item_period(self, href: str) -> tuple[datetime.datetime, datetime.datetime]:
        """The day in the item's URL: its acquisition's, in UTC."""
        day = datetime.datetime.strptime(ITEM.search(href)["date"], "%Y-%m-%d").replace(tzinfo=datetime.timezone.utc)
        return day, day + datetime.timedelta(days=1)

    def _item_id(self, href: str) -> str:
        """``<collect id>-<quadkey>``, as :meth:`_normalise` gives it."""
        m = ITEM.search(href)
        return f"{m['collect']}-{m['quadkey']}"

    def _normalise(self, item: dict, href: str) -> dict:
        """``<collect id>-<quadkey>`` for its id (no slashes), and the
        standard ``license`` (its collections', the same for every event)
        and ``eo:cloud_cover`` (Maxar's ``tile:clouds_percent``) in its
        properties."""
        item["id"] = self._item_id(href)
        props = item["properties"]
        props.setdefault("license", LICENSE)
        if "eo:cloud_cover" not in props and "tile:clouds_percent" in props:
            props["eo:cloud_cover"] = props["tile:clouds_percent"]
        return item
