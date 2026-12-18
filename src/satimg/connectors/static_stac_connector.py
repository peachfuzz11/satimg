"""A connector over a static STAC catalogue: a tree of ``catalog.json`` /
item files in a bucket, with no search API behind it.

``search`` walks the tree from :attr:`StaticSTACConnector.CATALOG` down,
level by level, fetching each level's catalogues in parallel. A child
catalogue whose title or directory names a date period -- ``2025``,
``2025-08``, ``2025-08-13``, as both buckets lay theirs out -- is skipped
when that period falls outside the search's time range, so a narrow date
range reads only a handful of catalogues (a catalogue whose branches are
named for something else turns this off, see
:meth:`StaticSTACConnector._period`). An item whose URL alone shows it lies
outside the search area is dropped unfetched (see
:meth:`StaticSTACConnector._footprint`); every item left is fetched and
filtered on its ``datetime`` and geometry here. Without a time range the
whole catalogue is read: a few thousand small files, some seconds.

Everything is anonymous; nothing needs an account.
"""

from __future__ import annotations

import abc
import datetime
import logging
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin

import requests
import shapely.geometry

from satimg.connectors.connector import Connector
from satimg.connectors.connector_utils import stream_to_zip
from satimg.connectors.static_stac_utils import absolute_assets, link_period, overlaps, parse_datetime, utc
from satimg.geojson import geometry_of

logger = logging.getLogger(__name__)

#: parallel requests while walking a catalogue
WORKERS = 16


class StaticSTACConnector(Connector, abc.ABC):
    """A :class:`Connector` over a static STAC catalogue rooted at
    :attr:`CATALOG`. A subclass sets :attr:`CATALOG`, may narrow the items
    with :meth:`_wanted` / :meth:`_footprint` / :meth:`_item_period`, turn
    off date pruning with :meth:`_period`, give items its own ids with
    :meth:`_normalise`, and implements ``download``."""

    #: URL of the root ``catalog.json``
    CATALOG: str

    def _get_session(self) -> requests.Session:
        """An anonymous session -- the buckets are public."""
        session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_maxsize=WORKERS)
        session.mount("https://", adapter)
        return session

    def _wanted(self, href: str) -> bool:
        """Whether to fetch the item at ``href`` -- every item by default; a
        catalogue that lists several product types side by side (Capella's)
        picks its own by file name here, before any item is fetched."""
        return True

    def _period(self, link: dict) -> tuple[datetime.datetime, datetime.datetime] | None:
        """``[start, end)`` of the dates every item under the child ``link``
        lies in, to skip it when the search's time range misses that -- by
        default the period its title or directory names
        (:func:`~satimg.connectors.static_stac_utils.link_period`). ``None``
        means unknown: never skipped."""
        return link_period(link)

    def _footprint(self, href: str):
        """A shapely geometry (lon/lat) the item at ``href`` lies within, if
        its URL alone tells -- so a search skips items outside its area
        without fetching them; ``None``, fetch and check, by default."""
        return None

    def _item_period(self, href: str) -> tuple[datetime.datetime, datetime.datetime] | None:
        """``[start, end)`` of the item at ``href``'s datetime, if its URL
        alone tells -- so a search skips items outside its time range
        without fetching them; ``None``, fetch and check, by default."""
        return None

    def _members(self, item: dict) -> dict[str, str | bytes]:
        """The files of ``item``'s product folder as ``{"<product name>/<file>":
        url, or the content as bytes}`` -- what :meth:`download` zips and
        :meth:`open` reads in place. A subclass implements this."""
        raise NotImplementedError(f"{type(self).__name__} does not say which files make up a product")

    def download(self, item: dict, save_path: str) -> str:
        """Zip the product's files (see :meth:`_members`) to ``save_path``,
        as ``<product name>/<file>``."""
        members = self._members(item)
        logger.info("downloading %s -> %s", item["id"], save_path)
        return stream_to_zip(self._get_session(), members, save_path)

    def open(self, item: dict):
        """The product of ``item``, streamed: its rasters are read from the
        bucket by HTTP range requests, only the windows a read touches, and
        nothing is written to disk. Same as ``satimg.open`` on the folder
        :meth:`download` makes, only each read costs a few requests. Use
        ``with`` to release its handles."""
        from satimg.product import open as open_product
        from satimg.source.remote_source import RemoteSource

        return open_product(RemoteSource(self._members(item), self._get_session()))

    def _normalise(self, item: dict, href: str) -> dict:
        """The item as search returns it, once fetched from ``href`` and its
        asset hrefs made absolute -- as is by default; a catalogue whose ids
        don't suit a file name (Maxar's hold slashes) gives its own here,
        before any filter by id."""
        return item

    def _fetch_all(self, session: requests.Session, urls: list[str]) -> list[dict]:
        def fetch(url: str) -> dict:
            response = session.get(url, timeout=60)
            response.raise_for_status()
            return response.json()

        with ThreadPoolExecutor(WORKERS) as pool:
            return list(pool.map(fetch, urls))

    def _item_hrefs(self, session, start, stop, area=None) -> list[str]:
        """Every wanted item URL under :attr:`CATALOG` whose date catalogues
        overlap ``[start, stop]`` and, where its URL tells, whose own date
        does and whose footprint meets ``area`` (a shapely geometry, or
        ``None`` for anywhere)."""
        items, level = [], [self.CATALOG]
        while level:
            children = []
            for url, doc in zip(level, self._fetch_all(session, level)):
                for link in doc.get("links", []):
                    href = urljoin(url, link["href"])
                    if (link["rel"] == "item" and self._wanted(href) and self._may_meet(href, area)
                            and overlaps(self._item_period(href), start, stop)):
                        items.append(href)
                    elif link["rel"] == "child" and overlaps(self._period(link), start, stop):
                        children.append(href)
            logger.debug("static STAC: %d catalogue(s) read, %d item(s) so far", len(level), len(items))
            level = children
        return items

    def _may_meet(self, href: str, area) -> bool:
        if area is None:
            return True
        footprint = self._footprint(href)
        return footprint is None or area.intersects(footprint)

    def search(
        self,
        geojson: dict | None = None,
        start_datetime: datetime.datetime | None = None,
        stop_datetime: datetime.datetime | None = None,
        ids: list[str] | None = None,
        exclude_ids: list[str] | None = None,
        **kwargs,
    ) -> list[dict]:
        """STAC items (dicts) whose ``datetime`` lies in ``[start_datetime,
        stop_datetime]`` (naive datetimes are UTC) and whose geometry
        intersects ``geojson``, oldest first -- their asset hrefs made
        absolute (a catalogue may give them relative to the item's file)."""
        start, stop = utc(start_datetime), utc(stop_datetime)
        session = self._get_session()
        area = shapely.geometry.shape(geometry_of(geojson)) if geojson is not None else None
        hrefs = self._item_hrefs(session, start, stop, area)
        items = []
        for href, item in zip(hrefs, self._fetch_all(session, hrefs)):
            absolute_assets(item, href)
            item = self._normalise(item, href)
            t = parse_datetime(item["properties"]["datetime"])
            if (start and t < start) or (stop and t > stop):
                continue
            if area is not None and not area.intersects(shapely.geometry.shape(item["geometry"])):
                continue
            if (ids and item["id"] not in ids) or (exclude_ids and item["id"] in exclude_ids):
                continue
            items.append(item)
        items.sort(key=lambda i: i["properties"]["datetime"])
        logger.debug("static STAC search: %d of %d item(s) match", len(items), len(hrefs))
        return items

