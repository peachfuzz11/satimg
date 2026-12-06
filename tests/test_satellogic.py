"""SatellogicL1 against a real EarthView tile (Nevada, 2022-07-01), kept
whole by ``tests/minify_optical.py`` -- a tile is 384 x 384 already."""

import datetime
import json
import shutil
import zipfile

import numpy
import pytest
import shapely.geometry

import satimg
from satimg.products.satellogic.l1.satellogic_l1 import SatellogicL1
from satimg.products.satellogic.l1.satellogic_l1_connector import SatellogicL1Connector
from satimg.products.satellogic.l1.satellogic_l1_parsing import footprint_from_name
from satimg.readers.thumbnail import THUMBNAIL_SIZE
from satimg.registry import resolve
from tests.conftest import PRODUCT_PATHS

FOLDER = PRODUCT_PATHS["satellogic"]
NAME = FOLDER.name


@pytest.fixture(scope="module")
def product():
    with satimg.open(str(FOLDER)) as p:
        yield p


@pytest.fixture(scope="module")
def item():
    return json.loads((FOLDER / f"{NAME}_metadata.json").read_text())


@pytest.mark.parametrize("name", [NAME, "20221120_101010_SN30_33S_500000_6200000"])
def test_resolves(name):
    assert resolve(name) is SatellogicL1


def test_opens_the_tile_folder(product, item):
    assert isinstance(product, SatellogicL1)
    assert product.shape == (4, 384, 384)
    assert product.dtype == numpy.uint16
    assert list(product.raw.band.values) == ["red", "green", "blue", "nir"]
    assert product.timestamp == datetime.datetime(2022, 7, 1, 19, 11, 18, 753643)
    assert product.transformer.crs.to_epsg() == 32611
    assert product.footprint["geometry"] == item["geometry"]
    attrs = product.metadata.attrs
    assert (attrs["platform"], attrs["gsd"], attrs["product_name"]) == ("newsat27", 1.0, "L1")
    assert attrs["off_nadir"] == pytest.approx(19.003, abs=1e-3)
    assert attrs["license"] == "CC-BY-4.0"


def test_grid_corner_is_the_tile_ids(product):
    # the id's easting / northing is the grid's top-left corner
    assert product.transformer.transform.c == 302_226 and product.transformer.transform.f == 4_501_997


def test_raw_is_toa_and_visual_shares_its_grid(product):
    raw, visual = product.raw.values, product.visual.values
    assert list(product.visual.band.values) == ["red", "green", "blue"]
    black = (visual == 0).all(axis=0)
    assert black[0, 0] and not black[-1, -1]  # the tile sits rotated in its grid
    numpy.testing.assert_array_equal((raw == 0).all(axis=0), black)
    on = ~black
    assert numpy.corrcoef(raw[0][on].astype(float), visual[0][on].astype(float))[0, 1] > 0.8


def test_overviews_and_thumbnails(product, tmp_path):
    assert product.visual_overviews == [1, 2]
    assert product.thumbnail().size == THUMBNAIL_SIZE
    folder = tmp_path / NAME
    shutil.copytree(FOLDER, folder, ignore=lambda d, files: [f for f in files if f.endswith(".png")])
    with satimg.open(str(folder)) as p:
        assert p.thumbnail().size == THUMBNAIL_SIZE  # rendered


def test_opens_a_zip(product, tmp_path):
    archive = tmp_path / "tile.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as z:
        for f in FOLDER.iterdir():
            z.write(f, f"{NAME}/{f.name}")
    with satimg.open(str(archive)) as p:
        assert isinstance(p, SatellogicL1)
        numpy.testing.assert_array_equal(p.raw.values, product.raw.values)


def test_footprint_from_name_holds_the_tile(item):
    tile = shapely.geometry.shape(item["geometry"])
    exact = footprint_from_name(f"{NAME}_metadata.json", margin=0)
    assert exact.symmetric_difference(tile).area / tile.area < 0.05
    assert footprint_from_name(NAME).contains(tile)  # grown by a tile: room to spare
    assert footprint_from_name("catalog.json") is None


# -- connector ------------------------------------------------------------------
def test_search_skips_tiles_far_from_the_area_unfetched():
    connector = SatellogicL1Connector()
    near = f"https://x/{NAME}_metadata.json"
    far = "https://x/20220701_191118_SN27_11N_402226_4501997_metadata.json"  # 100 km east
    point = shapely.geometry.Point(-119.3367, 40.6435)
    assert connector._may_meet(near, point)
    assert not connector._may_meet(far, point)


def test_item_id_is_the_items_file_name():
    connector = SatellogicL1Connector()
    href = "https://bucket/data/json/zone=11N/region=307602_4501997/date=2022-07-12/20220712_191748_SN27_11N_307602_4501997_metadata.json"
    assert connector._item_id(href) == "20220712_191748_SN27_11N_307602_4501997"
    assert connector._item_id("https://bucket/data/json/other.json") is None


def test_download_takes_toa_visual_quick_look_and_item(tmp_path, monkeypatch, item):
    fetched = {}

    def stream_to_zip(session, members, save_path):
        fetched.update(members)
        return save_path

    monkeypatch.setattr("satimg.products.satellogic.l1.satellogic_l1_connector.stream_to_zip", stream_to_zip)
    SatellogicL1Connector().download(item, str(tmp_path / "s.zip"))
    names = {f"{NAME}/{NAME}_{s}" for s in ("metadata.json", "TOA.tif", "VISUAL.tif", "thumbnail.png")}
    assert set(fetched) == names
    assert json.loads(fetched[f"{NAME}/{NAME}_metadata.json"]) == item
