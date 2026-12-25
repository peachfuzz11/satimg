"""Download helpers the connectors share: streaming a URL to a file, or
several into a zip."""

from __future__ import annotations

import logging
import os
import zipfile

import requests

logger = logging.getLogger(__name__)


def stream(session: requests.Session, url: str, out, attempts: int = 4) -> None:
    """Copy ``url`` into the binary file object ``out``, block by block.

    Some servers (USGS LandsatLook) are slow to send the first byte -- up to
    a minute or more -- and sometimes never do. Waiting for the headers is
    therefore retried on a fresh request; once data has started flowing a
    failure propagates, as ``out`` already holds a partial copy."""
    for attempt in range(1, attempts + 1):
        try:
            response = session.get(url, stream=True, timeout=(15, 120))
            response.raise_for_status()
            break
        except (requests.ConnectionError, requests.Timeout) as exc:
            if attempt == attempts:
                raise
            logger.warning("%s: %s; retrying (%d/%d)", url, exc, attempt, attempts - 1)
    with response:
        for block in response.iter_content(chunk_size=8 << 20):
            out.write(block)


def stream_to_zip(session: requests.Session, members: dict[str, str | bytes], save_path: str) -> str:
    """Stream each ``{archive name: url}`` of ``members`` into a zip at
    ``save_path`` -- or write it, if given its ``bytes`` rather than a URL
    -- members *stored* -- rasters are compressed already, and
    GDAL reads stored members in place at file speed (see
    :class:`~satimg.source.zip_source.ZipSource`). Written as a ``.part``
    file and only renamed into place once whole, so a failed download never
    leaves a truncated product behind."""
    partial = save_path + ".part"
    try:
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED) as archive:
            for name, url in members.items():
                logger.debug("fetching %s: %s", name, "<bytes>" if isinstance(url, bytes) else url)
                with archive.open(name, "w", force_zip64=True) as out:
                    if isinstance(url, bytes):
                        out.write(url)
                    else:
                        stream(session, url, out)
    except BaseException:
        if os.path.exists(partial):
            os.remove(partial)
        raise
    os.replace(partial, save_path)
    logger.info("wrote %s", save_path)
    return save_path
