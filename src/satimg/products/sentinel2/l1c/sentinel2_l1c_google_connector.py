"""Sentinel-2 L1C from Google's public bucket. Anonymous, no account::

    connector = get_connector("sentinel-2-l1c-google")
    items = connector.search(geojson=aoi, start_datetime=t0, stop_datetime=t1)
    connector.download(items[0], "/data/scene.zip")

Search is the Copernicus Data Space catalogue's (anonymous too); only the
download differs. The bucket holds each product as loose files, the same ones
the Copernicus zip does, so they are zipped here under ``<name>.SAFE/``.

It does not hold every product the catalogue lists. Above all, scenes ESA has
since reprocessed (mostly those from before 2024) are often there only under
their original processing baseline, another name -- and other pixel values.
Such a product is not substituted: ``download`` raises ``FileNotFoundError``,
and :class:`~satimg.products.sentinel2.l1c.sentinel2_l1c_connector.Sentinel2L1CConnector`
(which needs an account) has it.
"""

from __future__ import annotations

import logging
from urllib.parse import quote
from xml.etree import ElementTree

import requests

from satimg.connectors.connector_utils import stream_to_zip
from satimg.products.sentinel2.l1c.sentinel2_l1c_connector import Sentinel2L1CConnector

logger = logging.getLogger(__name__)

BUCKET = "gcp-public-data-sentinel-2"
_LIST_URL = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
_FILE_URL = f"https://storage.googleapis.com/{BUCKET}/"
_MANIFEST = "manifest.safe"


def product_prefix(name: str) -> str:
    """The bucket folder of the L1C product ``name`` (without ``.SAFE``):
    ``tiles/<UTM zone>/<latitude band>/<square>/<name>.SAFE/``."""
    tile = name.split("_")[5]  # T32VNH
    return f"tiles/{tile[1:3]}/{tile[3]}/{tile[4:6]}/{name}.SAFE/"


class Sentinel2L1CGoogleConnector(Sentinel2L1CConnector):
    """:class:`Sentinel2L1CConnector` with downloads from Google's bucket."""

    def __init__(self):
        super().__init__()

    def _get_session(self, *args, **kwargs) -> requests.Session:
        return requests.Session()

    def _list(self, session: requests.Session, prefix: str) -> list[str]:
        """The files under ``prefix``, relative to it."""
        names: list[str] = []
        params = {"prefix": prefix, "fields": "items(name),nextPageToken"}
        while True:
            response = session.get(_LIST_URL, params=params, timeout=300)
            response.raise_for_status()
            page = response.json()
            names += [o["name"].removeprefix(prefix) for o in page.get("items", [])]
            if "nextPageToken" not in page:
                # "<folder>_$folder$" objects are an upload tool's markers
                return [n for n in names if not n.endswith(("/", "_$folder$"))]
            params["pageToken"] = page["nextPageToken"]

    def download(self, item: dict, save_path: str) -> str:
        """Zip the product's files to ``save_path`` as ``<name>.SAFE/...``.
        Raises ``FileNotFoundError`` if the bucket does not hold the whole
        product, checked against the files its manifest lists."""
        name = item["id"].removesuffix(".SAFE")
        prefix = product_prefix(name)
        session = self._get_session()
        files = self._list(session, prefix)
        if _MANIFEST not in files:
            raise FileNotFoundError(f"{name} is not in gs://{BUCKET}")

        response = session.get(_FILE_URL + quote(prefix + _MANIFEST), timeout=300)
        response.raise_for_status()
        manifest = response.content
        listed = {
            location.get("href").removeprefix("./")
            for location in ElementTree.fromstring(manifest).iter("fileLocation")
        }
        missing = sorted(listed - set(files))
        if missing:
            raise FileNotFoundError(
                f"{name} is incomplete in gs://{BUCKET}: {len(missing)} of its "
                f"files are missing, e.g. {missing[0]}"
            )

        members = {
            f"{name}.SAFE/{file}": manifest if file == _MANIFEST else _FILE_URL + quote(prefix + file)
            for file in files
        }
        logger.info("downloading %s -> %s", name, save_path)
        return stream_to_zip(session, members, save_path)
