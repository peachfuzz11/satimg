"""Products read in place from HTTP(S) URLs -- nothing downloaded."""

from __future__ import annotations

import io
import os
from typing import BinaryIO

from satimg.source.source import Source

#: GDAL settings for streaming over HTTP, applied unless the caller set them:
#: no directory listing on open (a bucket would answer 403 or a huge page),
#: a cache of the blocks already fetched, and a retry for a dropped request
_GDAL_DEFAULTS = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "VSI_CACHE": "TRUE",
    "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "1",
}


class RemoteSource(Source):
    """A product whose files are URLs (or bytes held in memory) rather than
    paths: the layout a connector's ``download`` would zip, ``{relpath:
    url | bytes}`` under one root folder named like the product.

    Rasters are read by GDAL's ``/vsicurl/``, which fetches just the byte
    ranges a read needs -- a window of a cloud-optimised GeoTIFF costs a few
    requests, not the whole scene. Small files (a metadata JSON) are fetched
    whole by :meth:`open`, on each call. The server must honour HTTP range
    requests, and a raster that is not tiled or has no overviews streams
    badly: GDAL reads strips across the file.
    """

    is_directory = False

    def __init__(self, members: dict[str, str | bytes], session=None):
        """``members`` maps ``"<root>/<file>"`` (``<root>`` the product's
        name) to its URL, or to its content as ``bytes``. ``session`` is the
        ``requests.Session`` :meth:`open` fetches with."""
        roots = {key.split("/", 1)[0] for key in members}
        if len(roots) != 1 or any("/" not in key for key in members):
            raise ValueError(f"members must all sit under one root folder: {sorted(members)}")
        self._root = roots.pop()
        self._files = {key.split("/", 1)[1]: value for key, value in members.items()}
        self._session = session
        for name, value in _GDAL_DEFAULTS.items():
            os.environ.setdefault(name, value)

    @property
    def name(self) -> str:
        return self._root

    @property
    def path(self) -> str:
        return self._root

    def _get(self, relpath: str) -> str | bytes:
        try:
            return self._files[relpath.strip("/")]
        except KeyError:
            raise FileNotFoundError(f"{relpath} is not in {self._root}") from None

    def find_file(self, filename: str) -> str | None:
        return next((rel for rel in self._files if rel.rsplit("/", 1)[-1] == filename), None)

    def listdir(self, subdir: str = "") -> list[str]:
        prefix = subdir.strip("/") + "/" if subdir.strip("/") else ""
        children = [rel[len(prefix):].split("/", 1)[0] for rel in self._files if rel.startswith(prefix)]
        return list(dict.fromkeys(children))

    def open(self, relpath: str) -> BinaryIO:
        value = self._get(relpath)
        if isinstance(value, bytes):
            return io.BytesIO(value)
        import requests

        session = self._session or requests
        response = session.get(value, timeout=60)
        response.raise_for_status()
        return io.BytesIO(response.content)

    def raster_path(self, relpath: str) -> str:
        value = self._get(relpath)
        if isinstance(value, bytes):
            raise ValueError(f"{relpath} is held in memory, not at a URL: GDAL cannot stream it")
        return f"/vsicurl/{value}"

    def exists(self, relpath: str) -> bool:
        return relpath.strip("/") in self._files
