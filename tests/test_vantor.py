"""VantorVisual against a real Legion strip cut down by
``tests/minify_optical.py`` (Nepal floods, 2026-09-07; 512 x 512 across the
strip's edge, cloud inside, black outside)."""

import datetime
import json
import shutil
import zipfile

import numpy
import pytest

import satimg
from satimg.products.vantor.visual.vantor_visual import VantorVisual
from satimg.products.vantor.visual.vantor_visual_connector import VantorVisualConnector
from satimg.readers.thumbnail import THUMBNAIL_SIZE
from satimg.registry import resolve
from tests.conftest import PRODUCT_PATHS

FOLDER = PRODUCT_PATHS["vantor"]
NAME = FOLDER.name


@pytest.fixture(scope="module")
def product():
    with satimg.open(str(FOLDER)) as p:
        yield p


@pytest.fixture(scope="module")
def item():
    return json.loads((FOLDER / f"{NAME}.json").read_text())


def _copy(tmp_path, drop=()):
    folder = tmp_path / NAME
    shutil.copytree(FOLDER, folder, ignore=lambda d, files: [f for f in files if f.endswith(tuple(drop))])
    return folder


@pytest.mark.parametrize("name", [NAME, f"{NAME}.tif", "B040001101034010", "B1600011028DCE10"])
def test_resolves(name):
    assert resolve(name) is VantorVisual


def test_opens_the_product_folder(product, item):
    assert isinstance(product, VantorVisual)
    assert product.shape == (3, 512, 512)
    assert product.dtype == numpy.uint8
    assert list(product.raw.band.values) == ["red", "green", "blue"]
    assert product.timestamp == datetime.datetime(2026, 9, 7, 5, 7, 53, 249593)
    assert product.transformer.crs.to_epsg() == 4326
    assert product.footprint["geometry"] == item["geometry"]


def test_attrs_are_the_items_scene_values(product):
    attrs = product.metadata.attrs
    assert attrs["platform"] == "LG02"  # Vantor's vehicle_name
    assert attrs["gsd"] == attrs["pan_gsd"] == 0.54
    assert (attrs["off_nadir"], attrs["sun_elevation"], attrs["cloud_cover"]) == (39.36, 62.54, 93)
    assert (attrs["event"], attrs["phase"]) == ("Nepal-Flooding-Aug-2026", "post")
    assert attrs["license"] == "CC-BY-NC-4.0"
    assert not product.metadata.fields


def test_raw_and_visual_are_the_same_pixels(product):
    raw, visual = product.raw.values, product.visual.values
    assert list(product.visual.band.values) == ["red", "green", "blue"]
    numpy.testing.assert_array_equal(raw, visual)
    black = (visual == 0).all(axis=0)
    assert black[0, 0] and not black[-1, -1]  # off the strip / on it
    assert 0.4 < black.mean() < 0.7


def test_transformer_is_the_items_grid(product, item):
    lon, lat = item["geometry"]["coordinates"][0][0]
    assert tuple(product.transformer.rowcol_to_latlon((0, 0))[0]) == pytest.approx((lat, lon), abs=1e-9)


def test_overviews_and_thumbnails(product, tmp_path):
    assert product.visual_overviews == [1, 2, 4, 8, 16, 32]
    assert product.visual_overview(2).shape == (3, 256, 256)
    assert product.thumbnail().size == THUMBNAIL_SIZE  # the shipped .jpg
    with satimg.open(str(_copy(tmp_path, drop=[".jpg"]))) as p:
        assert p.thumbnail().size == THUMBNAIL_SIZE  # rendered


def test_opens_a_bare_tif_and_a_zip(product, tmp_path):
    with satimg.open(str(FOLDER / f"{NAME}.tif")) as p:
        assert p.shape == product.shape
    archive = tmp_path / "strip.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as z:
        for f in FOLDER.iterdir():
            z.write(f, f"{NAME}/{f.name}")
    with satimg.open(str(archive)) as p:
        assert isinstance(p, VantorVisual)
        numpy.testing.assert_array_equal(p.visual.values, product.visual.values)


def test_needs_the_item(tmp_path):
    with pytest.raises(FileNotFoundError, match="STAC item"):
        satimg.open(str(_copy(tmp_path, drop=[".json"])))


# -- connector ------------------------------------------------------------------
def test_never_skips_an_event_by_its_date():
    # the event's name is the disaster's month; it holds images from years before
    assert VantorVisualConnector()._period({"href": "./Nepal-Flooding-Aug-2026/collection.json"}) is None


def test_download_takes_image_quick_look_and_item(tmp_path, monkeypatch, item):
    fetched = {}

    def stream_to_zip(session, members, save_path):
        fetched.update(members)
        return save_path

    monkeypatch.setattr("satimg.products.vantor.visual.vantor_visual_connector.stream_to_zip", stream_to_zip)
    VantorVisualConnector().download(item, str(tmp_path / "v.zip"))
    assert set(fetched) == {f"{NAME}/{NAME}.json", f"{NAME}/{NAME}.tif", f"{NAME}/{NAME}.jpg"}
    assert json.loads(fetched[f"{NAME}/{NAME}.json"]) == item
    assert fetched[f"{NAME}/{NAME}.tif"] == item["assets"]["visual"]["href"]
