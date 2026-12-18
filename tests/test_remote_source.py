"""Streaming a product over HTTP: a ``RemoteSource`` (and a connector's
``open``) reads a product's rasters by range requests, never downloading it.
Served here by a local range-capable HTTP server from the Vantor test strip."""

import functools
import http.server
import json
import re
import threading

import numpy
import pytest

import satimg
from satimg.products.vantor.visual.vantor_visual_connector import VantorVisualConnector
from satimg.source.remote_source import RemoteSource
from tests.conftest import PRODUCT_PATHS

FOLDER = PRODUCT_PATHS["vantor"]
NAME = FOLDER.name


class _RangeHandler(http.server.SimpleHTTPRequestHandler):
    """A static file server that answers ``Range: bytes=a-b``."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        path = self.translate_path(self.path)
        try:
            data = open(path, "rb").read()
        except OSError:
            self.send_error(404)
            return
        lo, hi, code = 0, len(data) - 1, 200
        m = re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        if m:
            lo = int(m[1])
            hi = min(int(m[2]), len(data) - 1) if m[2] else len(data) - 1
            code = 206
        body = data[lo:hi + 1]
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Accept-Ranges", "bytes")
        if code == 206:
            self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(data)}")
        self.end_headers()
        self.wfile.write(body)

    do_HEAD = http.server.SimpleHTTPRequestHandler.do_HEAD


@pytest.fixture(scope="module")
def base_url():
    handler = functools.partial(_RangeHandler, directory=str(FOLDER.parent))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture(scope="module")
def item():
    return json.loads((FOLDER / f"{NAME}.json").read_text())


def _members(base_url, item):
    return {
        f"{NAME}/{NAME}.json": json.dumps(item).encode(),
        f"{NAME}/{NAME}.tif": f"{base_url}/{NAME}/{NAME}.tif",
    }


def test_members_must_share_one_root():
    with pytest.raises(ValueError):
        RemoteSource({"a/x.tif": "http://h/x.tif", "b/y.tif": "http://h/y.tif"})
    with pytest.raises(ValueError):
        RemoteSource({"x.tif": "http://h/x.tif"})


def test_source_lists_and_finds_files(base_url, item):
    source = RemoteSource(_members(base_url, item))
    assert source.name == source.path == NAME
    assert not source.is_directory
    assert sorted(source.listdir()) == [f"{NAME}.json", f"{NAME}.tif"]
    assert source.exists(f"{NAME}.tif") and not source.exists("nope.tif")
    assert source.find_file(f"{NAME}.tif") == f"{NAME}.tif"
    assert source.find_file("nope.tif") is None


def test_open_reads_bytes_and_urls(base_url, item):
    source = RemoteSource(_members(base_url, item))
    with source.open(f"{NAME}.json") as f:
        assert json.load(f) == item
    with source.open(f"{NAME}.tif") as f:
        assert f.read(4) in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")
    with pytest.raises(FileNotFoundError):
        source.open("nope.tif")


def test_raster_path_is_vsicurl_for_urls_only(base_url, item):
    source = RemoteSource(_members(base_url, item))
    assert source.raster_path(f"{NAME}.tif") == f"/vsicurl/{base_url}/{NAME}/{NAME}.tif"
    with pytest.raises(ValueError):
        source.raster_path(f"{NAME}.json")


def test_streamed_product_reads_the_same_pixels_as_the_local_one(base_url, item):
    with satimg.open(str(FOLDER)) as local, satimg.open(RemoteSource(_members(base_url, item))) as remote:
        assert type(remote) is type(local)
        assert (remote.width, remote.height, remote.bands) == (local.width, local.height, local.bands)
        assert remote.timestamp == local.timestamp
        assert remote.footprint == local.footprint
        numpy.testing.assert_array_equal(
            next(remote.patches(128)).raw.values, next(local.patches(128)).raw.values
        )


def test_connector_open_streams_its_members(base_url, item, monkeypatch):
    connector = VantorVisualConnector()
    monkeypatch.setattr(connector, "_members", lambda it: _members(base_url, it))
    with connector.open(item) as product:
        assert isinstance(product, satimg.VantorVisual)
        assert next(product.patches(64)).raw.shape == (3, 64, 64)


def test_connector_members_are_what_download_zips(item):
    members = VantorVisualConnector()._members(item)
    assert set(members) == {f"{NAME}/{NAME}.json", f"{NAME}/{NAME}.tif", f"{NAME}/{NAME}.jpg"}
