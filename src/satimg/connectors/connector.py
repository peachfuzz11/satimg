"""Connector base classes: search a STAC catalogue, download a product."""

from __future__ import annotations

import abc
import datetime
import logging
from collections.abc import Iterator

logger = logging.getLogger(__name__)


class Connector(abc.ABC):
    """Find and fetch products from a remote archive."""

    @abc.abstractmethod
    def search(
        self,
        geojson: dict | None = None,
        start_datetime: datetime.datetime | None = None,
        stop_datetime: datetime.datetime | None = None,
        **kwargs,
    ) -> list[dict]:
        ...

    def iter_search(
        self,
        geojson: dict | None = None,
        start_datetime: datetime.datetime | None = None,
        stop_datetime: datetime.datetime | None = None,
        **kwargs,
    ) -> Iterator[dict]:
        """The items :meth:`search` returns, one at a time. A connector that
        can page lazily overrides this so a large search never holds all its
        items in memory; by default it walks :meth:`search`'s list."""
        yield from self.search(geojson, start_datetime, stop_datetime, **kwargs)

    @abc.abstractmethod
    def download(self, item: dict, save_path: str) -> str:
        ...


class STACConnector(Connector, abc.ABC):
    """A :class:`Connector` backed by a pystac-client ``Client``.

    ``search`` is anonymous; subclasses add credentials only for ``download``.
    The STAC client is opened lazily on first ``search`` so a connector can be
    constructed offline.
    """

    STAC_ENDPOINT: str | None = None
    collection: str | None = None
    product_type: str | None = None
    # Items per STAC page. Pages are fetched back to back, and the Copernicus
    # STAC WAF answers 429 after a few rapid requests, so a large AOI that
    # spans several pages at the server's default of 10 never completes.
    page_size: int = 1000

    @property
    def client(self):
        client = getattr(self, "_client", None)
        if client is None:
            from pystac_client import Client

            logger.debug("opening STAC client: %s", self.STAC_ENDPOINT)
            client = self._client = Client.open(self.STAC_ENDPOINT)
        return client

    def search(
        self,
        geojson: dict | None = None,
        start_datetime: datetime.datetime | None = None,
        stop_datetime: datetime.datetime | None = None,
        ids: list[str] | None = None,
        exclude_ids: list[str] | None = None,
        **kwargs,
    ) -> list[dict]:
        items = list(self.iter_search(geojson, start_datetime, stop_datetime, ids, exclude_ids, **kwargs))
        logger.debug("STAC search returned %d item(s)", len(items))
        return items

    def iter_search(
        self,
        geojson: dict | None = None,
        start_datetime: datetime.datetime | None = None,
        stop_datetime: datetime.datetime | None = None,
        ids: list[str] | None = None,
        exclude_ids: list[str] | None = None,
        **kwargs,
    ) -> Iterator[dict]:
        """The search's items one at a time, fetching each STAC page only
        once the previous one is used up -- memory stays at about one page
        however many items match. Items are the catalogue's own dicts:
        ``pystac.Item`` objects built with the client as root stay referenced
        from it, so every item of every search would stay in memory."""
        if start_datetime and stop_datetime:
            dt = f"{start_datetime.isoformat()}/{stop_datetime.isoformat()}"
        elif start_datetime:
            dt = f"{start_datetime.isoformat()}/"
        elif stop_datetime:
            dt = f"/{stop_datetime.isoformat()}"
        else:
            dt = None

        query_filter = None
        if self.product_type and not ids:
            query_filter = {
                "filter": {
                    "op": "and",
                    "args": [
                        {"op": "=", "args": [{"property": "product:type"}, self.product_type]}
                    ],
                }
            }

        logger.debug(
            "STAC search: collection=%s datetime=%s ids=%s", self.collection, dt, ids
        )
        excluded = set(exclude_ids or ())
        for item in self.client.search(
            collections=[self.collection],
            datetime=dt,
            intersects=geojson,
            ids=ids,
            filter=query_filter,
            limit=self.page_size,
        ).items_as_dicts():
            if item["id"] not in excluded:
                yield item

    @abc.abstractmethod
    def _get_session(self, *args, **kwargs):
        ...
