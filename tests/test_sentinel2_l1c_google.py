import zipfile

import pytest

from satimg.connectors.connector_factory import get_connector
from satimg.products.sentinel2.l1c.sentinel2_l1c_google_connector import product_prefix

NAME = "S2A_MSIL1C_20260101T105031_N0511_R051_T05VNH_20260101T111111"
MANIFEST = b"""<x><fileLocation href="./MTD_MSIL1C.xml"/>
<fileLocation href="./GRANULE/g/IMG_DATA/B01.jp2"/></x>"""


class _Response:
    def __init__(self, body=b"", payload=None):
        self.content = body
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload

    def iter_content(self, chunk_size):
        yield self.content

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


class _Bucket:
    """A two-page listing of ``files`` (``{relative path: bytes}``)."""

    def __init__(self, files):
        self.files = {product_prefix(NAME) + k: v for k, v in files.items()}

    def get(self, url, params=None, **kwargs):
        if params is None:
            return _Response(self.files[url.split("gcp-public-data-sentinel-2/")[1].replace("%24", "$")])
        names = [{"name": n} for n in self.files if n.startswith(params["prefix"])]
        if "pageToken" in params:
            return _Response(payload={"items": names[1:]})
        return _Response(payload={"items": names[:1], "nextPageToken": "next"} if names else {})


def _connector(monkeypatch, files):
    connector = get_connector("sentinel-2-l1c-google")
    monkeypatch.setattr(connector, "_get_session", lambda: _Bucket(files))
    return connector


FILES = {
    "manifest.safe": MANIFEST,
    "MTD_MSIL1C.xml": b"mtd",
    "GRANULE/g/IMG_DATA/B01.jp2": b"band",
    "GRANULE_$folder$": b"marker",
}


def test_product_prefix_keeps_the_zone_zero_padded():
    assert product_prefix(NAME) == f"tiles/05/V/NH/{NAME}.SAFE/"


def test_download_zips_the_product(tmp_path, monkeypatch):
    path = str(tmp_path / "scene.zip")
    assert _connector(monkeypatch, FILES).download({"id": NAME}, path) == path
    with zipfile.ZipFile(path) as archive:
        root = f"{NAME}.SAFE/"
        assert {n: archive.read(n) for n in archive.namelist()} == {
            root + k: v for k, v in FILES.items() if not k.endswith("$folder$")
        }
        assert all(i.compress_type == zipfile.ZIP_STORED for i in archive.infolist())


@pytest.mark.parametrize(
    "files, match",
    [
        ({}, "is not in"),
        ({k: v for k, v in FILES.items() if "B01" not in k}, "1 of its files"),
    ],
)
def test_absent_or_incomplete_product_raises(tmp_path, monkeypatch, files, match):
    path = tmp_path / "scene.zip"
    with pytest.raises(FileNotFoundError, match=match):
        _connector(monkeypatch, files).download({"id": NAME}, str(path))
    assert not list(tmp_path.iterdir())
