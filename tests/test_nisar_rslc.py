import shutil
import zipfile

import numpy
import pytest

import satimg
from satimg.connectors.connector_factory import get_connector
from satimg.geoid import geoid_height
from satimg.products.nisar.rslc.nisar_rslc import NisarRSLC
from satimg.products.nisar.rslc.nisar_rslc_connector import NisarRSLCConnector
from satimg.readers.thumbnail import THUMBNAIL_SIZE
from satimg.registry import resolve
from tests import nisar_rslc_fixture as fx
from tests.test_helper import h5_reads

SPEED = 10.0  # m/s


@pytest.fixture(scope="module")
def h5_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("nisar_rslc") / fx.NAME
    fx.build(path)
    return path


@pytest.fixture(scope="module")
def product(h5_path):
    with satimg.open(str(h5_path)) as p:
        yield p


@pytest.mark.parametrize("name", [
    fx.NAME,
    fx.NAME[:-3],  # a directory / zip of the same name
    "NISAR_L1_UR_RSLC_035_005_D_083_4005_DHDH_A_20261105T132813_20261105T132832_P05023_F_P_J_001.h5",
])
def test_resolves(name):
    assert resolve(name) is NisarRSLC


def test_a_gcov_is_not_an_rslc():
    from satimg.products.nisar.gcov.nisar_gcov import NisarGCOV

    assert resolve("NISAR_L2_PR_GCOV_008_029_D_010_4005_DHDH_A_20260801T061010_20260801T061025_P05023_F_F_J_001.h5") is NisarGCOV


# -- product ------------------------------------------------------------------
def test_opens_a_bare_h5(product):
    assert isinstance(product, NisarRSLC)
    assert product.shape == (2, fx.HEIGHT, fx.WIDTH)
    assert list(product.raw.band.values) == ["HH", "HV"]
    assert product.timestamp.isoformat() == "2026-08-01T06:10:17.750000"
    attrs = product.metadata.attrs
    assert (attrs["look_direction"], attrs["pass"]) == ("left", "descending")
    assert attrs["slant_range_spacing"] == fx.RANGE_STEP
    assert attrs["zero_doppler_time_spacing"] == fx.TIME_STEP
    assert product.bounds() == pytest.approx(fx.BOUNDS)


def test_opens_an_h5_saved_without_its_extension(h5_path, tmp_path):
    bare = tmp_path / fx.NAME.removesuffix(".h5")
    shutil.copy(h5_path, bare)
    with satimg.open(str(bare)) as p:
        assert isinstance(p, NisarRSLC)
        assert p.shape == (2, fx.HEIGHT, fx.WIDTH)


def test_open_reads_no_pixels(h5_path):
    with h5_reads() as reads, satimg.open(str(h5_path)) as p:
        assert p.height == fx.HEIGHT
    assert reads and not [r for r in reads if "/swaths/" in r[0] and r[2] >= fx.HEIGHT * fx.WIDTH]


def test_raw_is_the_complex_image_with_zeros_outside_the_swath(product):
    assert product.dtype == numpy.complex64
    hh = product.raw.sel(band="HH").values
    assert abs(hh[fx.SHIP]) ** 2 == pytest.approx(fx.SHIP_POWER, rel=1e-5)
    assert abs(hh[0, 100]) ** 2 == pytest.approx(fx.SEA_POWER, rel=1e-5)
    assert numpy.angle(hh[fx.SHIP]) == pytest.approx(numpy.pi / 4, abs=1e-5)  # the phase survives
    assert (hh[:, :10] == 0).all()
    assert abs(product.raw.sel(band="HV").values[fx.SHIP]) ** 2 == pytest.approx(fx.SHIP_POWER / 10, rel=1e-5)


def test_visual_ship_bright_sea_dark_nodata_black(product):
    v = product.visual.values[0]
    assert product.visual.dtype == numpy.uint8
    assert v[fx.SHIP] > 240
    assert v[0, 100] < 40
    assert (v[:, :10] == 0).all()


def test_patches_carry_the_ship(product):
    patch = next(p for p in product.patches_at([(fx.SHIP[1], fx.SHIP[0])], 64))
    assert patch.visual.values[0, 32, 32] > 240
    assert patch.raw.dtype == numpy.complex64
    assert patch.meta.sample()["incidence_angle"] == pytest.approx(_incidence_on_the_geoid(), abs=5e-3)


def test_thumbnail(product):
    assert product.thumbnail().size == THUMBNAIL_SIZE


def test_zip_native(h5_path, tmp_path):
    archive = tmp_path / (fx.NAME[:-3] + ".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as z:
        z.write(h5_path, fx.NAME)
    with satimg.open(str(archive)) as p:
        assert isinstance(p, NisarRSLC)
        assert abs(p.raw.sel(band="HH").values[fx.SHIP]) ** 2 == pytest.approx(fx.SHIP_POWER, rel=1e-5)


def test_a_granule_with_only_frequency_b_reads_that(tmp_path):
    # real low-bandwidth granules (NASV) hold no frequency A
    path = tmp_path / fx.NAME
    fx.build(path, frequency="frequencyB")
    with satimg.open(str(path)) as p:
        assert p.shape == (2, fx.HEIGHT, fx.WIDTH)
        assert p.metadata.attrs["frequency"] == "B"
        assert abs(p.raw.sel(band="HH").values[fx.SHIP]) ** 2 == pytest.approx(fx.SHIP_POWER, rel=1e-5)


def _incidence_on_the_geoid() -> float:
    # the fixture's incidence falls 0.001 degrees per metre of height
    return fx.INCIDENCE_0 - 0.001 * float(geoid_height(*fx.TARGET))


def test_the_cube_is_read_at_the_geoid_not_the_ellipsoid(product):
    # a ship floats on the geoid; the fixture's sea is ~40 m above the ellipsoid, where the cube's values differ
    sea = float(geoid_height(*fx.TARGET))
    assert abs(sea) > 20
    assert product.metadata.incidence_angle.at((fx.HEIGHT / 2, fx.WIDTH / 2)) != pytest.approx(fx.INCIDENCE_0, abs=0.01)
    # and its nodes are where a target `sea` metres up appears: the cube's own coordinates at that height
    from pyproj import Transformer

    g = product.transformer._gcps[len(product.transformer._gcps) // 2]
    x, y = fx.utm(g.row, g.col)
    lon, lat = Transformer.from_crs(fx.EPSG, 4326, always_xy=True).transform(x + 0.1 * float(geoid_height(g.y, g.x)), y)
    assert (g.x, g.y) == pytest.approx((lon, lat), abs=1e-9)
    ellipsoid = Transformer.from_crs(fx.EPSG, 4326, always_xy=True).transform(x, y)
    assert abs(g.x - ellipsoid[0]) > 1e-6  # not the ellipsoid's


# -- geometry ------------------------------------------------------------------
def test_transformer_passes_through_the_geolocation_cube(product):
    # a node at line / sample (row, col) is at the cube's UTM position, at the geoid height there
    # (the fixture's coordinates move 0.1 m per metre of height)
    from pyproj import Transformer

    to_latlon = Transformer.from_crs(fx.EPSG, 4326, always_xy=True)
    gcps = product.transformer._gcps
    assert len(gcps) == len(fx.CUBE_ROWS) * len(fx.CUBE_COLS)
    for g in gcps[:: len(gcps) // 12]:
        x, y = fx.utm(g.row, g.col)
        lon, lat = to_latlon.transform(x + 0.1 * float(geoid_height(g.y, g.x)), y)
        assert (g.x, g.y) == pytest.approx((lon, lat), abs=1e-9)
        assert product.transformer.latlon_to_rowcol((lat, lon))[0] == pytest.approx((g.row, g.col), abs=1e-3)


def test_metadata_is_the_cube_at_sea_level(product):
    m = product.metadata
    assert set(m.fields) >= {"incidence_angle", "slant_range", "los_east", "along_track_north", "ground_track_velocity"}
    centre = (fx.HEIGHT / 2, fx.WIDTH / 2)
    assert m.incidence_angle.at(centre) == pytest.approx(_incidence_on_the_geoid(), abs=5e-3)
    assert m.slant_range.at(centre) == pytest.approx(fx.RANGE_0 + fx.RANGE_STEP * fx.WIDTH / 2, abs=fx.RANGE_STEP)
    assert m.slant_range.at((10, 0)) == pytest.approx(fx.RANGE_0, abs=1e-6)
    assert m.ground_track_velocity.at(centre) == pytest.approx(6_900.0)


@pytest.fixture(scope="module")
def centre(product):
    """The pixel the synthetic orbit images broadside."""
    return tuple(product.transformer.latlon_to_rowcol(fx.TARGET)[0])


def test_orbit_is_timed_from_the_granule_centre(product):
    orbit = product.metadata.attrs["orbit"]
    assert orbit["epoch"] == "2026-08-01T06:10:17.750000Z"
    assert orbit["times"][0] == pytest.approx(-fx.ORBIT_OFFSET)


def test_heading_to_los_follows_the_left_look(product, centre):
    assert product.heading_to_los(centre, fx.LOOK) == pytest.approx(0.0, abs=1e-2)
    assert abs(product.heading_to_los(centre, fx.PLATFORM_HEADING)) == pytest.approx(90.0, abs=1e-2)


def test_closing_target_shifts_forward_by_the_textbook_amount(product, centre):
    towards_satellite = (fx.LOOK + 180) % 360
    shift = product.doppler_azimuth_shift_m(centre, SPEED, towards_satellite)
    expected = SPEED * numpy.sin(numpy.deg2rad(fx.INCIDENCE_0)) * fx.SLANT_RANGE_0 / 7_600.0
    assert shift == pytest.approx(expected, rel=1e-3)
    assert product.doppler_azimuth_shift_m(centre, SPEED, fx.LOOK) == pytest.approx(-expected, rel=1e-3)


def test_correct_position_undoes_the_shift(product, centre):
    towards_satellite = (fx.LOOK + 180) % 360
    true_lat, true_lon = product.transformer.rowcol_to_latlon(centre)[0]
    shift = product.doppler_pixel_shift(centre, SPEED, towards_satellite)
    seen_lat, seen_lon = product.transformer.rowcol_to_latlon(numpy.add(centre, shift))[0]
    lat, lon = product.correct_position(seen_lat, seen_lon, SPEED, towards_satellite)
    assert (lat, lon) == pytest.approx((true_lat, true_lon), abs=1e-5)


def test_stored_geometry_keeps_the_sar_methods(product, centre):
    stored = satimg.SAROrbitGeometry.from_dict(product.geometry.to_dict())
    assert (stored.height, stored.width) == (fx.HEIGHT, fx.WIDTH)
    assert stored.doppler_azimuth_shift_m(centre, SPEED, 10.0) == pytest.approx(
        product.doppler_azimuth_shift_m(centre, SPEED, 10.0)
    )


# -- connector ----------------------------------------------------------------
def test_connector_searches_asf_for_rslc(monkeypatch):
    from satimg.connectors import asf_connector

    seen = {}

    class Reply:
        def raise_for_status(self):
            pass

        def json(self):
            return {"features": [{"properties": {"sceneName": fx.NAME[:-3], "url": "https://asf/x.h5"}}]}

    monkeypatch.setattr(asf_connector.requests, "get", lambda url, params, timeout: seen.update(params=params) or Reply())
    connector = get_connector("nisar-rslc")
    assert isinstance(connector, NisarRSLCConnector)
    items = connector.search()
    assert (seen["params"]["dataset"], seen["params"]["processingLevel"]) == ("NISAR", "RSLC")
    assert items[0]["assets"]["data"]["href"] == "https://asf/x.h5"


# -- native frame: rows run along the platform heading, samples along the (left) look ---------------
def _angle_diff(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def test_heading_in_image_follows_the_radar_frame(product, centre):
    for offset, image in ((0.0, 180.0), (180.0, 0.0), (-90.0, 90.0), (90.0, 270.0)):
        got = product.heading_in_image(centre, (fx.PLATFORM_HEADING + offset) % 360.0)
        assert _angle_diff(got, image) == pytest.approx(0.0, abs=1.5)  # (UTM convergence)
    for heading in (0.0, 73.0, 190.0, 300.0):
        image = product.heading_in_image(centre, heading)
        assert _angle_diff(product.heading_from_image(centre, image), heading) == pytest.approx(0.0, abs=1e-6)


def test_the_doppler_shift_runs_along_the_rows(product, centre):
    d_row, d_col = product.doppler_pixel_shift(centre, SPEED, (fx.LOOK + 180) % 360)
    assert d_row > 0 and abs(d_col) < 0.05 * d_row  # a closing target, later in azimuth time


def test_scene_key_ignores_what_a_reprocessing_changes():
    key = "NISAR_L1_PR_RSLC_037_086_A_030_2005_DHDH_A_20261205T034839_20261205T034851"
    for name in (
        key + "_P05036_N_P_J_001.h5",
        key + "_P05030_F_F_J_002",  # another release of the same acquisition
        key + "_P05036_N_P_J_001.zip",
    ):
        assert satimg.scene_key(name) == key
    assert satimg.scene_key(fx.NAME) == fx.NAME.split("_P05023")[0]
    # the GCOV of the same acquisition is another product
    assert satimg.scene_key(key.replace("_L1_", "_L2_").replace("RSLC", "GCOV") + "_P05036_N_P_J_001.h5") != key
