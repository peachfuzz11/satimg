import datetime
import json
import zipfile

import numpy
import pytest

import satimg
from satimg.products.vantor.visual.vantor_visual import VantorVisual
from satimg.products.vantor.visual.vantor_visual_connector import VantorVisualConnector
from satimg.readers.thumbnail import THUMBNAIL_SIZE
from satimg.registry import resolve
from tests import vantor_fixture as fx


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return fx.build(tmp_path_factory.mktemp("vantor"))


@pytest.fixture(scope="module")
def product(folder):
    with satimg.open(str(folder)) as p:
        yield p


@pytest.mark.parametrize("name", [fx.NAME, f"{fx.NAME}.tif", "B110001101732410", "B1600011028DCE10"])
def test_resolves(name):
    assert resolve(name) is VantorVisual


def test_opens_the_product_folder(product):
    assert isinstance(product, VantorVisual)
    assert product.shape == (3, fx.HEIGHT, fx.WIDTH)
    assert product.dtype == numpy.uint8
    assert list(product.raw.band.values) == ["red", "green", "blue"]
    assert product.timestamp == datetime.datetime(2026, 10, 28, 4, 41, 54, 901073)
    assert product.transformer.crs.to_epsg() == 4326
    assert product.footprint["geometry"] == fx.ITEM["geometry"]


def test_attrs_are_the_items_scene_values(product):
    attrs = product.metadata.attrs
    assert attrs["platform"] == "WV03"
    assert attrs["gsd"] == attrs["pan_gsd"] == 0.31
    assert (attrs["off_nadir"], attrs["sun_elevation"], attrs["cloud_cover"]) == (5.89, 43.64, 0)
    assert (attrs["event"], attrs["phase"]) == (fx.EVENT, "post")
    assert attrs["license"] == "CC-BY-NC-4.0"
    assert not product.metadata.fields


def test_raw_and_visual_are_the_same_pixels(product):
    raw, visual = product.raw.values, product.visual.values
    assert visual.dtype == numpy.uint8
    assert list(product.visual.band.values) == ["red", "green", "blue"]
    numpy.testing.assert_array_equal(raw, visual)
    assert tuple(visual[:, fx.SHIP[0], fx.SHIP[1]]) == fx.BRIGHT
    assert tuple(visual[:, 200, 150]) == fx.GROUND
    assert (visual[:, 0, 0] == 0).all()


def test_transformer_is_the_lat_lon_grid(product):
    lat, lon = product.transformer.rowcol_to_latlon((0, 0))[0]
    assert (lat, lon) == pytest.approx((fx.LAT0, fx.LON0))


def test_overviews_and_rendered_thumbnail(product):
    assert product.visual_overviews == [1, 2, 4]
    assert product.visual_overview(2).shape == (3, fx.HEIGHT // 2, fx.WIDTH // 2)
    assert product.thumbnail().size == THUMBNAIL_SIZE


def test_shipped_thumbnail_wins(tmp_path):
    with satimg.open(str(fx.build(tmp_path, thumbnail=True))) as p:
        assert set(p.thumbnail().getdata()) == {(77, 77, 77)}


def test_opens_a_bare_tif_and_a_zip(folder, tmp_path):
    with satimg.open(str(folder / f"{fx.NAME}.tif")) as p:
        assert p.shape == (3, fx.HEIGHT, fx.WIDTH)
    archive = tmp_path / "strip.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as z:
        for f in folder.iterdir():
            z.write(f, f"{fx.NAME}/{f.name}")
    with satimg.open(str(archive)) as p:
        assert isinstance(p, VantorVisual)
        assert tuple(p.visual.values[:, fx.SHIP[0], fx.SHIP[1]]) == fx.BRIGHT


def test_needs_the_item(folder, tmp_path):
    bare = tmp_path / fx.NAME
    bare.mkdir()
    (bare / f"{fx.NAME}.tif").write_bytes((folder / f"{fx.NAME}.tif").read_bytes())
    with pytest.raises(FileNotFoundError, match="STAC item"):
        satimg.open(str(bare))


# -- connector ------------------------------------------------------------------
def test_never_skips_an_event_by_its_date():
    # the event's name is the disaster's month; it holds images from years before
    assert VantorVisualConnector()._period({"href": f"./{fx.EVENT}/collection.json"}) is None


def test_download_takes_image_quick_look_and_item(tmp_path, monkeypatch):
    fetched = {}

    def stream_to_zip(session, members, save_path):
        fetched.update(members)
        return save_path

    monkeypatch.setattr("satimg.products.vantor.visual.vantor_visual_connector.stream_to_zip", stream_to_zip)
    VantorVisualConnector().download(fx.ITEM, str(tmp_path / "v.zip"))
    assert set(fetched) == {f"{fx.NAME}/{fx.NAME}.json", f"{fx.NAME}/{fx.NAME}.tif", f"{fx.NAME}/{fx.NAME}.jpg"}
    assert json.loads(fetched[f"{fx.NAME}/{fx.NAME}.json"]) == fx.ITEM
    assert fetched[f"{fx.NAME}/{fx.NAME}.tif"] == fx.ITEM["assets"]["visual"]["href"]
