"""The Copernicus Data Space connector the Sentinel-1, Sentinel-2 and
Sentinel-3 connectors share.

Downloads need a (free) Copernicus Data Space account. Pass it explicitly::

    Sentinel2L1CConnector(username="me@example.com", password="...")

or set ``CDSE_USERNAME`` / ``CDSE_PASSWORD`` in the environment.

``open`` reads a Sentinel-1 GRD or Sentinel-2 L1C in place instead of
downloading it, from ESA's EOPF Sentinel Zarr Samples service: ESA's own
re-publication of the products as Zarr. Open, no account, and the pixels are
identical to the SAFE's.
"""

from __future__ import annotations

import datetime
import logging
import os
import re
import zipfile

import requests

from satimg.connectors._credentials import Credentials
from satimg.connectors.connector import STACConnector

logger = logging.getLogger(__name__)

_REDIRECTS = (301, 302, 303, 307, 308)

_TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
)


class CopernicusDataspaceConnector(STACConnector):
    STAC_ENDPOINT = "https://stac.dataspace.copernicus.eu/v1/"
    ENV_PREFIX = "CDSE"
    SERVICE = "Copernicus Data Space"

    #: the EOPF Zarr samples' STAC, and this collection's id there (None: not published as Zarr)
    EOPF_STAC = "https://stac.core.eopf.eodc.eu"
    ZARR_COLLECTION: str | None = None

    def __init__(self, username: str | None = None, password: str | None = None):
        self._username = username
        self._password = password

    def _zarr_pattern(self, name: str) -> re.Pattern:
        """The ids the EOPF service may give the product named ``name`` (no
        ``.SAFE``): the same acquisition, but its own processing -- a
        Sentinel-1 GRD's closing four hex digits differ."""
        return re.compile("^" + re.escape(name.rsplit("_", 1)[0]) + "_[0-9A-F]{4}$")

    def _zarr_store(self, item: dict):
        """``(store, SAFE name)`` of ``item``'s product in the EOPF Zarr
        samples, or None if the service has no such product (yet: it lags the
        archive, by days for Sentinel-2). Its ids are the SAFE's, minus
        ``.SAFE`` and the ``_COG`` the Data Space adds to a Sentinel-1 GRD's --
        except for the processing identifier (the closing hash of a Sentinel-1
        id; baseline and generation time of a Sentinel-2 one), which differs, so
        the service is searched around the acquisition time for the id that
        matches all the rest."""
        if self.ZARR_COLLECTION is None:
            return None
        from satimg.source.zarr_store import ZarrStore

        name = item["id"].removesuffix(".SAFE").removesuffix("_COG")
        sensed = datetime.datetime.strptime(re.search(r"\d{8}T\d{6}", name)[0], "%Y%m%dT%H%M%S")
        window = datetime.timedelta(minutes=2)
        response = requests.get(
            f"{self.EOPF_STAC}/collections/{self.ZARR_COLLECTION}/items",
            params={"datetime": f"{(sensed - window).isoformat()}Z/{(sensed + window).isoformat()}Z", "limit": 100},
            timeout=60,
        )
        response.raise_for_status()
        pattern = self._zarr_pattern(name)
        matches = [f for f in response.json()["features"] if pattern.match(f["id"])]
        if not matches:
            return None
        found_item = max(matches, key=lambda f: f["id"])
        return ZarrStore(found_item["assets"]["product"]["href"]), f"{found_item['id']}.SAFE"

    def open(self, item: dict):
        """The product of ``item`` read in place from ESA's Zarr copy: only the
        chunks a read touches are fetched, nothing is written to disk, and no
        account is needed. Use ``with`` to release its handles.

        Raises ``LookupError`` if the service does not (yet) have the product --
        it lags the archive, by days for Sentinel-2 -- and ``NotImplementedError``
        for a collection it does not publish: ``download`` those."""
        if self.ZARR_COLLECTION is None:
            raise NotImplementedError(f"{self.collection} cannot be read in place; download it")
        from satimg.product import open as open_product
        from satimg.source.zarr_source import ZarrSource

        found = self._zarr_store(item)
        if found is None:
            raise LookupError(f"{item['id']} is not in the EOPF Zarr samples (yet); download it")
        return open_product(ZarrSource(*found))

    def _credentials(self) -> Credentials:
        return Credentials.resolve(
            self._username,
            self._password,
            service=self.SERVICE,
            env_prefix=self.ENV_PREFIX,
        )

    def download(self, item: dict, save_path: str) -> str:
        """Stream the product's zip to ``save_path`` (a Sentinel-1 GRD is a
        GB or two, so never held in memory), via a ``.part`` file so a failed
        or corrupt download never leaves a truncated product behind."""
        logger.info("downloading %s -> %s", item["id"], save_path)
        session = self._get_session()
        # "Product" for Sentinel-1 / -2 items, "product" for Sentinel-3
        assets = item["assets"]
        url = (assets.get("Product") or assets["product"])["href"]
        # follow redirects by hand: requests drops the bearer token on a
        # redirect to another host, and the download host needs it
        response = session.get(url, allow_redirects=False, stream=True, timeout=300)
        while response.status_code in _REDIRECTS:
            response.close()
            url = response.headers["Location"]
            logger.debug("redirect %d -> %s", response.status_code, url)
            response = session.get(url, allow_redirects=False, stream=True, timeout=300)

        partial = save_path + ".part"
        try:
            with response:
                response.raise_for_status()
                with open(partial, "wb") as f:
                    for block in response.iter_content(chunk_size=8 << 20):
                        f.write(block)
            with zipfile.ZipFile(partial) as archive:
                if archive.testzip() is not None:
                    raise zipfile.BadZipFile("invalid zip archive")
        except BaseException:
            if os.path.exists(partial):
                os.remove(partial)
            raise
        os.replace(partial, save_path)
        logger.info("wrote %s (%d bytes)", save_path, os.path.getsize(save_path))
        return save_path

    def _get_session(self, *args, **kwargs) -> requests.Session:
        creds = self._credentials()
        logger.debug("requesting %s access token for %s", self.SERVICE, creds.username)
        response = requests.post(
            _TOKEN_URL,
            data={
                "client_id": "cdse-public",
                "username": creds.username,
                "password": creds.password,
                "grant_type": "password",
            },
        )
        response.raise_for_status()
        session = requests.Session()
        session.headers["Authorization"] = f"Bearer {response.json()['access_token']}"
        logger.debug("obtained %s access token", self.SERVICE)
        return session
