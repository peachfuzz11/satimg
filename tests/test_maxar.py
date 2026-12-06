"""Maxar open-data tiles: VantorVisual against a real ARD tile cut down by
``tests/minify_optical.py`` (WorldView-2 over Tampa, 2022-04-20, from the
Hurricane Ian event; 512 x 512 across the tile's black edge), and
MaxarVisualConnector's tile grid and item URLs."""

import datetime
import json

import numpy
import pyproj
import pytest
import shapely.geometry

import satimg
from satimg.connectors.connector_factory import get_connector
from satimg.products.vantor.visual.maxar_visual_connector import MaxarVisualConnector
from satimg.products.vantor.visual.vantor_visual import VantorVisual
from satimg.products.vantor.visual.vantor_visual_parsing import tile_footprint
from satimg.registry import resolve, scene_key
from tests.conftest import PRODUCT_PATHS

FOLDER = PRODUCT_PATHS["maxar"]
NAME = FOLDER.name
UTC = datetime.timezone.utc
HREF = ("https://maxar-opendata.s3.amazonaws.com/events/Hurricane-Ian-9-26-2022/ard/"
        "17/031331120213/2022-04-20/10300100D0965E00.json")


@pytest.fixture(scope="module")
def product():
    with satimg.open(str(FOLDER)) as p:
        yield p


@pytest.fixture(scope="module")
def item():
    return json.loads((FOLDER / f"{NAME}.json").read_text())


def test_resolves_and_keeps_its_name_as_scene_key():
    assert resolve(NAME) is VantorVisual
    assert scene_key(NAME) == NAME  # each tile its own scene


def test_opens_the_tile_folder(product, item):
    assert isinstance(product, VantorVisual)
    assert product.shape == (3, 512, 512)
    assert product.dtype == numpy.uint8
    assert product.timestamp == datetime.datetime(2022, 4, 20, 16, 16, 11)
    assert product.transformer.crs.to_epsg() == 32617  # the tile's UTM zone, not EPSG:4326
    assert product.footprint["geometry"] == item["geometry"]


def test_attrs(product):
    attrs = product.metadata.attrs
    assert (attrs["platform"], attrs["gsd"]) == ("WV02", 0.47)
    assert (attrs["license"], attrs["cloud_cover"]) == ("CC-BY-NC-4.0", 0)
    assert attrs["event"] == "10300100D0965E00"  # a tile's collection is its acquisition


def test_pixels_and_thumbnail(product):
    visual = product.visual.values
    numpy.testing.assert_array_equal(product.raw.values, visual)
    black = (visual == 0).all(axis=0)
    assert black[0].all() and not black[-1].any()  # above the tile's edge / below it
    assert product.thumbnail().size[0] > 0  # no quick-look shipped: rendered


# -- the tile grid ------------------------------------------------------------
def _utm_bounds(polygon, epsg):
    xs, ys = pyproj.Transformer.from_crs(4326, epsg, always_xy=True).transform(*polygon.exterior.xy)
    return min(xs), min(ys), max(xs), max(ys)


@pytest.mark.parametrize("zone, quadkey, epsg, bounds", [
    # real tiles' grids (their items' proj:bbox where the image fills the tile)
    (17, "031331013013", 32617, (314843.75, 3149843.75, 320156.25, 3155156.25)),
    (60, "213311212303", 32760, (284843.75, 5929843.75, 290156.25, 5935156.25)),  # south: false northing
])
def test_tile_footprint_is_the_tiles_square(zone, quadkey, epsg, bounds):
    assert _utm_bounds(tile_footprint(zone, quadkey, margin=0), epsg) == pytest.approx(bounds, abs=0.01)


def test_tile_footprint_holds_the_tiles_image(item):
    footprint = tile_footprint(17, "031331120213")
    assert footprint.contains(shapely.geometry.shape(item["geometry"]))


# -- connector ------------------------------------------------------------------
def test_the_factory_knows_it():
    connector = get_connector("maxar-visual")
    assert isinstance(connector, MaxarVisualConnector)
    assert connector.CATALOG == "https://maxar-opendata.s3.amazonaws.com/events/catalog.json"


def test_item_urls_give_tile_and_day():
    connector = MaxarVisualConnector()
    assert connector._wanted(HREF)
    assert not connector._wanted(HREF.replace("/ard/17/031331120213/2022-04-20/10300100D0965E00.json",
                                              "/ard/acquisition_collections/10300100D0965E00_collection.json"))
    assert connector._item_id(HREF) == NAME
    assert connector._footprint(HREF).equals(tile_footprint(17, "031331120213"))
    assert connector._item_period(HREF) == (datetime.datetime(2022, 4, 20, tzinfo=UTC),
                                            datetime.datetime(2022, 4, 21, tzinfo=UTC))


def test_search_results_get_a_flat_id_licence_and_cloud_cover():
    item = {"id": "17/031331120213/10300100D0965E00", "properties": {"tile:clouds_percent": 3}}
    item = MaxarVisualConnector()._normalise(item, HREF)
    assert item["id"] == NAME
    assert (item["properties"]["license"], item["properties"]["eo:cloud_cover"]) == ("CC-BY-NC-4.0", 3)


def test_download_takes_the_image_and_the_item(tmp_path, monkeypatch, item):
    fetched = {}

    def stream_to_zip(session, members, save_path):
        fetched.update(members)
        return save_path

    monkeypatch.setattr("satimg.products.vantor.visual.vantor_visual_connector.stream_to_zip", stream_to_zip)
    MaxarVisualConnector().download(item, str(tmp_path / "t.zip"))
    assert set(fetched) == {f"{NAME}/{NAME}.json", f"{NAME}/10300100D0965E00-visual.tif"}
