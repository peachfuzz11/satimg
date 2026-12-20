"""PlanetOrtho against a real SkySat scene cut down by
``tests/minify_optical.py`` (Hurricane Melissa, Savanna-la-Mar, Jamaica,
2025-11-03; 512 x 512 at the scene's edge, with its pan-sharpened image)."""

import datetime
import json
import shutil
import zipfile

import numpy
import pytest

import satimg
from satimg.products.planet.ortho import planet_ortho_parsing
from satimg.products.planet.ortho.planet_ortho import PlanetOrtho
from satimg.products.planet.ortho.planet_ortho_connector import PlanetOrthoConnector
from satimg.readers.thumbnail import THUMBNAIL_SIZE
from satimg.registry import resolve
from tests.conftest import PRODUCT_PATHS

FOLDER = PRODUCT_PATHS["planet"]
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


@pytest.mark.parametrize("name", [
    NAME,                            # SkySat scene
    "20261124_155042_89_300a",       # Pelican
    "20261115_154121_51_255d",       # PlanetScope
    "20260626_123541_ssc5_u0001",    # SkySat collect
])
def test_resolves(name):
    assert resolve(name) is PlanetOrtho


@pytest.mark.parametrize("name", ["558-1068", "quarterly-mosaic-2026Q1", "L15-1234E-5678N"])
def test_mosaics_do_not_resolve(name):
    with pytest.raises(satimg.UnknownProductError):
        resolve(name)


def test_opens_the_scene_folder(product, item):
    assert isinstance(product, PlanetOrtho)
    assert product.shape == (4, 512, 512)
    assert product.dtype == numpy.uint16
    assert list(product.raw.band.values) == ["blue", "green", "red", "nir"]  # no descriptions: by count
    assert product.timestamp == datetime.datetime(2025, 11, 3, 13, 29, 26, 342000)
    assert product.transformer.crs.to_epsg() == 32617
    assert product.footprint["geometry"] == item["geometry"]


def test_attrs_are_the_items_scene_values(product):
    attrs = product.metadata.attrs
    assert (attrs["platform"], attrs["constellation"], attrs["item_type"]) == ("SSC1", "skysat", "SkySatScene")
    assert (attrs["off_nadir"], attrs["sun_elevation"], attrs["cloud_cover"]) == (23.6, 29.1, 0)
    assert (attrs["phase"], attrs["raw_asset"]) == ("post", "pansharpened")
    assert attrs["license"] == "CC-BY-NC-4.0"  # the catalogue's: the item has none


def test_visual_is_planets_rgb_and_raw_shares_its_grid(product):
    raw, visual = product.raw.values, product.visual.values
    assert product.visual.dtype == numpy.uint8
    assert list(product.visual.band.values) == ["red", "green", "blue"]  # the alpha band left out
    black = (visual == 0).all(axis=0)
    assert black[0, 0] and not black[-1, -1]  # off the scene / on it
    numpy.testing.assert_array_equal((raw == 0).all(axis=0), black)  # the same no-data, pixel for pixel
    # on the scene, red is red in both
    on = ~black
    assert numpy.corrcoef(raw[2][on].astype(float), visual[0][on].astype(float))[0, 1] > 0.8


def test_overviews_and_thumbnails(product, tmp_path):
    assert product.visual_overviews == [1, 3, 9]
    assert product.visual_overview(3).sizes["band"] == 3
    assert product.thumbnail().size == THUMBNAIL_SIZE
    with satimg.open(str(_copy(tmp_path, drop=["_thumbnail.png"]))) as p:
        assert p.thumbnail().size == THUMBNAIL_SIZE  # rendered


def test_without_the_analytic_image_raw_is_the_visual(product, tmp_path):
    with satimg.open(str(_copy(tmp_path, drop=["_pansharpened.tif"]))) as p:
        assert p.metadata.attrs["raw_asset"] == "visual"
        assert p.shape == (3, 512, 512)
        assert list(p.raw.band.values) == ["red", "green", "blue"]
        numpy.testing.assert_array_equal(p.raw.values, product.visual.values)


@pytest.mark.parametrize("count, names", [
    (4, ("blue", "green", "red", "nir")),
    (8, ("coastal_blue", "blue", "green_i", "green", "yellow", "red", "rededge", "nir")),
    (5, ("b1", "b2", "b3", "b4", "b5")),
])
def test_band_names_without_descriptions(tmp_path, count, names):
    import rasterio
    from rasterio.transform import from_origin

    path = tmp_path / "a.tif"
    with rasterio.open(path, "w", driver="GTiff", width=8, height=8, count=count, dtype="uint16",
                       crs="EPSG:32617", transform=from_origin(500_000, 0, 1, 1)) as dst:
        dst.write(numpy.zeros((count, 8, 8), "uint16"))
    assert planet_ortho_parsing.band_names(str(path)) == names


def test_band_names_from_descriptions(tmp_path):
    import rasterio

    path = tmp_path / "a.tif"
    shutil.copy(FOLDER / f"{NAME}_pansharpened.tif", path)
    with rasterio.open(path, "r+") as dst:
        for i, name in enumerate(("blue", "green", "red", "nir_narrow"), 1):
            dst.set_band_description(i, name)
    assert planet_ortho_parsing.band_names(str(path)) == ("blue", "green", "red", "nir_narrow")


def test_opens_a_zip(product, tmp_path):
    archive = tmp_path / "scene.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as z:
        for f in FOLDER.iterdir():
            z.write(f, f"{NAME}/{f.name}")
    with satimg.open(str(archive)) as p:
        assert isinstance(p, PlanetOrtho)
        numpy.testing.assert_array_equal(p.raw.values, product.raw.values)


# -- connector ------------------------------------------------------------------
def test_wants_scenes_not_mosaics():
    connector = PlanetOrthoConnector()
    base = "https://data.source.coop/planet/disasterdata/e/pre-event"
    assert connector._wanted(f"{base}/skysat-2025-11-03/items/{NAME}/{NAME}.json")
    assert not connector._wanted(f"{base}/basemap-2026q3/items/558-1068/558-1068.json")
    assert not connector._wanted(f"{base}/quarterly-mosaic/items/quarterly-mosaic-2026Q1.json")
    assert connector._period({"href": "./hurricane-melissa-2025/catalog.json"}) is None


@pytest.mark.parametrize("analytic", [False, True])
def test_download_takes_visual_mask_quick_look_and_item(tmp_path, monkeypatch, item, analytic):
    fetched = {}

    def fake(session, members, save_path):
        fetched.update(members)
        return save_path

    monkeypatch.setattr("satimg.products.planet.ortho.planet_ortho_connector.stream_to_zip", fake)
    # the saved item is as search returned it: asset hrefs made absolute
    # (the catalogue's are relative, and this item has no self link)
    found = item
    satimg.get_connector("planet-ortho", analytic=analytic).download(found, str(tmp_path / "p.zip"))
    files = {"visual.tif", "udm2.tif", "thumbnail.png"} | ({"pansharpened.tif"} if analytic else set())
    assert set(fetched) == {f"{NAME}/{NAME}.json"} | {f"{NAME}/{NAME}_{f}" for f in files}
    assert fetched[f"{NAME}/{NAME}_visual.tif"].startswith("https://data.source.coop/planet/disasterdata/")
    assert json.loads(fetched[f"{NAME}/{NAME}.json"]) == found
