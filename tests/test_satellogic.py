import datetime
import json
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
from tests import satellogic_fixture as fx


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return fx.build(tmp_path_factory.mktemp("satellogic"))


@pytest.fixture(scope="module")
def product(folder):
    with satimg.open(str(folder)) as p:
        yield p


@pytest.mark.parametrize("name", [fx.NAME, "20221120_101010_SN30_33S_500000_6200000"])
def test_resolves(name):
    assert resolve(name) is SatellogicL1


def test_opens_the_tile_folder(product):
    assert isinstance(product, SatellogicL1)
    assert product.shape == (4, fx.SIZE, fx.SIZE)
    assert product.dtype == numpy.uint16
    assert list(product.raw.band.values) == ["red", "green", "blue", "nir"]
    assert product.timestamp == datetime.datetime(2022, 7, 1, 19, 11, 18, 753643)
    assert product.transformer.crs.to_epsg() == fx.EPSG
    attrs = product.metadata.attrs
    assert (attrs["platform"], attrs["gsd"], attrs["product_name"]) == ("newsat27", 1.0, "L1")
    assert (attrs["off_nadir"], attrs["altitude_km"], attrs["license"]) == (19.0, 495.975, "CC-BY-4.0")


def test_raw_is_toa_and_visual_is_satellogics_rgb(product):
    raw, v = product.raw.values, product.visual.values
    assert raw[:, fx.SHIP[0], fx.SHIP[1]].tolist() == [fx.SHIP_DN] * 4
    assert raw[:, 300, 100].tolist() == [fx.SEA_DN] * 4
    assert list(product.visual.band.values) == ["red", "green", "blue"]
    assert tuple(v[:, fx.SHIP[0], fx.SHIP[1]]) == fx.BRIGHT
    assert (v[:, 0, -1] == 0).all() and (raw[:, 0, -1] == 0).all()


def test_overviews_and_thumbnails(product, tmp_path):
    assert product.visual_overviews == [1, 2]
    assert product.thumbnail().size == THUMBNAIL_SIZE
    with satimg.open(str(fx.build(tmp_path, thumbnail=True))) as p:
        assert set(p.thumbnail().getdata()) == {(77, 77, 77)}


def test_opens_a_zip(folder, tmp_path):
    archive = tmp_path / "tile.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as z:
        for f in folder.iterdir():
            z.write(f, f"{fx.NAME}/{f.name}")
    with satimg.open(str(archive)) as p:
        assert isinstance(p, SatellogicL1)
        assert p.raw.values[0, fx.SHIP[0], fx.SHIP[1]] == fx.SHIP_DN


def test_footprint_from_name_holds_the_tile():
    tile = shapely.geometry.shape(fx.ITEM["geometry"])
    exact = footprint_from_name(f"{fx.NAME}_metadata.json", margin=0)
    assert exact.symmetric_difference(tile).area / tile.area < 0.05
    assert footprint_from_name(fx.NAME).contains(tile)  # grown by a tile: room to spare
    assert footprint_from_name("catalog.json") is None


# -- connector ------------------------------------------------------------------
def test_search_skips_tiles_far_from_the_area_unfetched():
    connector = SatellogicL1Connector()
    near = f"https://x/{fx.NAME}_metadata.json"
    far = "https://x/20220701_191118_SN27_11N_402226_4501997_metadata.json"  # 100 km east
    point = shapely.geometry.Point(-119.3367, 40.6435)
    assert connector._may_meet(near, point)
    assert not connector._may_meet(far, point)


def test_download_takes_toa_visual_quick_look_and_item(tmp_path, monkeypatch):
    fetched = {}

    def stream_to_zip(session, members, save_path):
        fetched.update(members)
        return save_path

    monkeypatch.setattr("satimg.products.satellogic.l1.satellogic_l1_connector.stream_to_zip", stream_to_zip)
    SatellogicL1Connector().download(fx.ITEM, str(tmp_path / "s.zip"))
    names = {f"{fx.NAME}/{fx.NAME}_{s}" for s in ("metadata.json", "TOA.tif", "VISUAL.tif", "thumbnail.png")}
    assert set(fetched) == names
    assert json.loads(fetched[f"{fx.NAME}/{fx.NAME}_metadata.json"]) == fx.ITEM
