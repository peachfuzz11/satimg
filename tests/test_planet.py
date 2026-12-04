import datetime
import json
import zipfile

import numpy
import pytest

import satimg
from satimg.connectors.connector_utils import stream_to_zip
from satimg.products.planet.ortho import planet_ortho_parsing
from satimg.products.planet.ortho.planet_ortho import PlanetOrtho
from satimg.products.planet.ortho.planet_ortho_connector import PlanetOrthoConnector
from satimg.readers.thumbnail import THUMBNAIL_SIZE
from satimg.registry import resolve
from tests import optical_fixture
from tests import planet_fixture as fx


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return fx.build(tmp_path_factory.mktemp("planet"))


@pytest.fixture(scope="module")
def product(folder):
    with satimg.open(str(folder)) as p:
        yield p


@pytest.mark.parametrize("name", [
    fx.NAME,                         # Pelican
    "20261115_154121_51_255d",       # PlanetScope
    "20260626_123541_ssc5_u0001",    # SkySat collect
    "20251103_132926_ssc1d3_0024",   # SkySat scene
])
def test_resolves(name):
    assert resolve(name) is PlanetOrtho


@pytest.mark.parametrize("name", ["558-1068", "quarterly-mosaic-2026Q1", "L15-1234E-5678N"])
def test_mosaics_do_not_resolve(name):
    with pytest.raises(satimg.UnknownProductError):
        resolve(name)


def test_opens_the_scene_folder(product):
    assert isinstance(product, PlanetOrtho)
    assert product.shape == (len(fx.BANDS), fx.HEIGHT, fx.WIDTH)
    assert product.dtype == numpy.uint16
    assert list(product.raw.band.values) == list(fx.BANDS)
    assert product.timestamp == datetime.datetime(2026, 11, 24, 15, 50, 42, 899530)
    assert product.transformer.crs.to_epsg() == fx.EPSG
    assert product.footprint["geometry"] == fx.ITEM["geometry"]


def test_attrs_are_the_items_scene_values(product):
    attrs = product.metadata.attrs
    assert (attrs["platform"], attrs["constellation"], attrs["item_type"]) == ("300a", "pelican", "PelicanScene")
    assert (attrs["off_nadir"], attrs["sun_elevation"], attrs["cloud_cover"]) == (12.1, 64.7, 2)
    assert attrs["phase"] == "post"
    assert attrs["raw_asset"] == "pansharpened"
    assert attrs["license"] == "CC-BY-NC-4.0"  # the catalogue's: the item has none


def test_raw_is_the_analytic_image(product):
    raw = product.raw.values
    assert raw[:, fx.SHIP[0], fx.SHIP[1]].tolist() == [fx.SHIP_DN] * len(fx.BANDS)
    assert raw[:, 10, 10].tolist() == [fx.SEA_DN] * len(fx.BANDS)


def test_visual_is_planets_rgb_without_the_alpha(product):
    v = product.visual.values
    assert product.visual.dtype == numpy.uint8
    assert list(product.visual.band.values) == ["red", "green", "blue"]
    assert tuple(v[:, fx.SHIP[0], fx.SHIP[1]]) == fx.BRIGHT
    assert tuple(v[:, 10, 10]) == fx.SEA
    assert (v[:, -1, -1] == 0).all()


def test_overviews_and_rendered_thumbnail(product):
    assert product.visual_overviews == [1, 3, 9]
    assert product.visual_overview(3).sizes["band"] == 3
    assert product.thumbnail().size == THUMBNAIL_SIZE


def test_without_the_analytic_image_raw_is_the_visual(tmp_path):
    with satimg.open(str(fx.build(tmp_path, analytic=False, thumbnail=True))) as p:
        assert p.metadata.attrs["raw_asset"] == "visual"
        assert p.shape == (3, fx.HEIGHT, fx.WIDTH)
        assert list(p.raw.band.values) == ["red", "green", "blue"]
        numpy.testing.assert_array_equal(p.raw.values, p.visual.values)
        assert set(p.thumbnail().getdata()) == {(77, 77, 77)}


@pytest.mark.parametrize("count, names", [
    (4, ("blue", "green", "red", "nir")),
    (8, ("coastal_blue", "blue", "green_i", "green", "yellow", "red", "rededge", "nir")),
    (5, ("b1", "b2", "b3", "b4", "b5")),
])
def test_band_names_without_descriptions(tmp_path, count, names):
    from rasterio.transform import from_origin

    path = tmp_path / "a.tif"
    optical_fixture.write_tif(path, numpy.zeros((count, 16, 16), "uint16"), crs="EPSG:32617",
                              transform=from_origin(500_000, 0, 1, 1), overviews=())
    assert planet_ortho_parsing.band_names(str(path)) == names


def test_opens_a_zip(folder, tmp_path):
    archive = tmp_path / "scene.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as z:
        for f in folder.iterdir():
            z.write(f, f"{fx.NAME}/{f.name}")
    with satimg.open(str(archive)) as p:
        assert isinstance(p, PlanetOrtho)
        assert p.raw.values[0, fx.SHIP[0], fx.SHIP[1]] == fx.SHIP_DN


# -- connector ------------------------------------------------------------------
def test_wants_scenes_not_mosaics():
    connector = PlanetOrthoConnector()
    base = "https://data.source.coop/planet/disasterdata/e/pre-event"
    assert connector._wanted(f"{base}/pelican-2026-11-24/items/{fx.NAME}/{fx.NAME}.json")
    assert not connector._wanted(f"{base}/basemap-2026q3/items/558-1068/558-1068.json")
    assert not connector._wanted(f"{base}/quarterly-mosaic/items/quarterly-mosaic-2026Q1.json")
    assert connector._period({"href": "./gironde-wildfire-2026/catalog.json"}) is None


def _absolute(item):
    base = "https://data.source.coop/planet/disasterdata/x/"
    assets = {k: {**a, "href": base + a["href"][2:]} for k, a in item["assets"].items()}
    return {**item, "assets": assets}


@pytest.mark.parametrize("analytic", [False, True])
def test_download_takes_visual_mask_quick_look_and_item(tmp_path, monkeypatch, analytic):
    fetched = {}

    def fake(session, members, save_path):
        fetched.update(members)
        return save_path

    monkeypatch.setattr("satimg.products.planet.ortho.planet_ortho_connector.stream_to_zip", fake)
    item = _absolute(fx.ITEM)
    satimg.get_connector("planet-ortho", analytic=analytic).download(item, str(tmp_path / "p.zip"))
    files = {"visual.tif", "udm2.tif", "thumbnail.png"} | ({"pansharpened.tif"} if analytic else set())
    assert set(fetched) == {f"{fx.NAME}/{fx.NAME}.json"} | {f"{fx.NAME}/{fx.NAME}_{f}" for f in files}
    assert fetched[f"{fx.NAME}/{fx.NAME}_visual.tif"] == item["assets"]["visual"]["href"]
    assert json.loads(fetched[f"{fx.NAME}/{fx.NAME}.json"]) == item


def test_stream_to_zip_writes_bytes_members(tmp_path):
    path = stream_to_zip(None, {"a/a.json": b'{"id": "a"}'}, str(tmp_path / "a.zip"))
    with zipfile.ZipFile(path) as z:
        assert z.read("a/a.json") == b'{"id": "a"}'
