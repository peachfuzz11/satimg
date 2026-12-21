import json
import zipfile

import numpy
import pytest
import xarray

import satimg
from satimg.connectors.connector_factory import get_connector
from satimg.geoid import geoid_height
from satimg.products.sentinel1.grd.sentinel1_grd import Sentinel1GRD
from satimg.products.sentinel1.slc import sentinel1_slc_parsing as parsing
from satimg.products.sentinel1.slc.sentinel1_slc import Sentinel1SLC
from satimg.products.sentinel1.slc.sentinel1_slc_asf_connector import Sentinel1SLCASFConnector
from satimg.registry import resolve, scene_key
from satimg.source.source_factory import open_source
from tests import sentinel1_slc_fixture as fx

SPEED = 7.5  # m/s


@pytest.fixture(scope="module")
def safe(tmp_path_factory):
    return fx.build(tmp_path_factory.mktemp("s1slc"))


@pytest.fixture(scope="module")
def product(safe):
    """The first swath alone, deburst."""
    with Sentinel1SLC(open_source(str(safe)), deswath=False) as p:
        yield p


@pytest.fixture(scope="module")
def stacked(safe):
    """The swath as the product ships it: bursts stacked, their overlap kept."""
    with Sentinel1SLC(open_source(str(safe)), deburst=False) as p:
        yield p


@pytest.mark.parametrize("name", [
    fx.NAME,
    "S1B_IW_SLC__1SSH_20200407T185759_20200407T185826_021042_027EAA_ABCD.SAFE",
    "S1C_EW_SLC__1SDH_20250101T000000_20250101T000100_000001_000001_0000.SAFE",
])
def test_resolves(name):
    assert resolve(name) is Sentinel1SLC


def test_a_grd_is_not_a_slc():
    assert resolve("S1A_IW_GRDH_1SDV_20210102T224803_20210102T224828_035965_04368F_4953_COG.SAFE") is Sentinel1GRD


def test_scene_key_ignores_the_unique_id():
    assert scene_key(fx.NAME) == "S1A_IW_SLC__1SDV_20260801T061010_20260801T061037_059999_07AAAA"
    assert scene_key(fx.NAME.replace("1234", "ABCD") + ".zip") == scene_key(fx.NAME)


# -- parsing ------------------------------------------------------------------
def test_swath_files_pair_each_measurement_with_its_annotation(safe):
    files = parsing.swath_files(open_source(str(safe)))
    assert list(files) == ["IW1", "IW2"]
    assert list(files["IW1"]) == ["vv", "vh"]
    for pol in files["IW2"].values():
        assert pol["measurement"].startswith("measurement/s1a-iw2-slc-") and pol["measurement"].endswith(".tiff")
        assert pol["annotation"].startswith("annotation/s1a-iw2-slc-") and pol["annotation"].endswith(".xml")


def test_a_safe_without_slc_swaths_is_refused(tmp_path):
    (tmp_path / "measurement").mkdir()
    (tmp_path / "annotation").mkdir()
    with pytest.raises(FileNotFoundError):
        parsing.swath_files(open_source(str(tmp_path)))


# -- product ------------------------------------------------------------------
def test_opens_the_first_swath_when_not_merging(product):
    assert isinstance(product, Sentinel1SLC)
    assert (product.swath, product.swaths, product.mode) == ("IW1", ["IW1", "IW2"], "IW")
    assert product.shape == (2, fx.DEBURSTED_HEIGHT, fx.WIDTH)
    assert list(product.raw.band.values) == ["VV", "VH"]
    assert product.timestamp.isoformat() == "2026-08-01T06:10:23.500000"
    attrs = product.metadata.attrs
    assert (attrs["swath"], attrs["lines_per_burst"], attrs["burst_count"]) == ("IW1", fx.LINES_PER_BURST, fx.BURSTS)
    assert attrs["pass"] == "Ascending"


def test_picks_a_swath(safe):
    with Sentinel1SLC(open_source(str(safe)), swath="iw2") as p:
        assert p.swath == "IW2"
        # IW2's own image: no ship in it
        assert abs(p.raw.sel(band="VV").values[fx.SHIP_DEBURSTED]) ** 2 == pytest.approx(fx.SEA_POWER, rel=1e-2)
    with pytest.raises(ValueError, match="IW3"):
        Sentinel1SLC(open_source(str(safe)), swath="IW3")


def test_raw_is_the_complex_image(product):
    assert product.dtype == numpy.complex64
    vv = product.raw.sel(band="VV").values
    assert abs(vv[fx.SHIP_DEBURSTED]) ** 2 == pytest.approx(fx.SHIP_POWER, rel=1e-2)
    assert abs(vv[10, 10]) ** 2 == pytest.approx(fx.SEA_POWER, rel=1e-2)
    assert numpy.angle(vv[fx.SHIP_DEBURSTED]) == pytest.approx(numpy.pi / 4, abs=1e-2)  # the phase survives
    # the zero first line of every burst falls in an overlap, where the burst before is nearer: only the first remains
    assert numpy.flatnonzero((vv == 0).all(axis=1)).tolist() == [0]
    assert abs(product.raw.sel(band="VH").values[10, 10]) ** 2 == pytest.approx(fx.SEA_POWER / 16, rel=1e-2)


def test_visual_ship_bright_sea_dark_invalid_black(product):
    v = product.visual.values[0]
    assert product.visual.dtype == numpy.uint8
    assert v[fx.SHIP_DEBURSTED] > 240
    assert v[10, 10] < 100
    assert numpy.flatnonzero((v == 0).all(axis=1)).tolist() == [0]


def test_patches_carry_the_ship(product):
    patch = next(p for p in product.patches_at([(fx.SHIP[1], fx.SHIP_DEBURSTED[0])], 32))
    assert patch.visual.values[0, 16, 16] > 240
    assert patch.raw.dtype == numpy.complex64


def test_thumbnail_is_greyscale_preview(product):
    assert product.thumbnail().mode == "L"


def test_zip_native(safe, tmp_path):
    archive = tmp_path / (fx.NAME[:-5] + ".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as z:
        for f in sorted(safe.rglob("*")):
            z.write(f, f"{fx.NAME}/{f.relative_to(safe)}")
    with satimg.open(str(archive)) as p:
        assert isinstance(p, Sentinel1SLC)
        assert abs(p.raw.sel(band="VV").values[fx.SHIP_DEBURSTED]) ** 2 == pytest.approx(fx.SHIP_POWER, rel=1e-2)
        with next(p.units()) as unit:  # a unit of a zip reads through the zip, which stays open
            assert unit.shape == (2, fx.LINES_PER_BURST, fx.WIDTH)
            assert abs(unit.raw.sel(band="VV").values[285, 300]) ** 2 == pytest.approx(fx.SHIP_POWER, rel=1e-2)
        assert p.raw.sel(band="VV").values.shape == p.shape[1:]


# -- geometry ------------------------------------------------------------------
def test_metadata_is_the_geolocation_grid(product):
    m = product.metadata
    assert set(m.fields) == {"incidence_angle", "elevation_angle", "slant_range_time", "height"}
    assert m.incidence_angle.at((0, 0)) == pytest.approx(fx.INCIDENCE_0)
    assert m.incidence_angle.at((0, fx.WIDTH - 1)) == pytest.approx(fx.INCIDENCE_0 + 0.01 * (fx.WIDTH - 1))


def test_the_default_transformer_is_the_grid_moved_by_slant_range_layover(product):
    # a ship on the geoid sits dz * cos(incidence) of slant range nearer than the grid's own point
    terrain, default = product.terrain_transformer._gcps, product.transformer._gcps
    assert len(terrain) == len(fx.NODE_ROWS) * len(fx.NODE_COLS)
    for g, m in zip(terrain, default, strict=True):
        inc = numpy.radians(fx.INCIDENCE_0 + 0.01 * g.col)
        shift = (0.0 - float(geoid_height(g.y, g.x))) * numpy.cos(inc) / fx.RANGE_SPACING
        assert m.row == g.row and m.col == pytest.approx(g.col + shift, abs=1e-6)


@pytest.fixture(scope="module")
def centre(product):
    return tuple(product.transformer.latlon_to_rowcol(fx.TARGET)[0])


def test_heading_to_los_follows_the_right_look(product, centre):
    assert product.heading_to_los(centre, fx.LOOK) == pytest.approx(0.0, abs=0.1)
    assert abs(product.heading_to_los(centre, fx.PLATFORM_HEADING)) == pytest.approx(90.0, abs=0.1)


def test_closing_target_shifts_forward_by_the_textbook_amount(product, centre):
    towards_satellite = (fx.LOOK + 180) % 360
    shift = product.doppler_azimuth_shift_m(centre, SPEED, towards_satellite)
    expected = SPEED * numpy.sin(numpy.deg2rad(fx.INCIDENCE_0)) * fx.SLANT_RANGE_0 / orbit_speed()
    assert shift == pytest.approx(expected, rel=2e-2)
    assert product.doppler_azimuth_shift_m(centre, SPEED, fx.LOOK) == pytest.approx(-expected, rel=2e-2)


def orbit_speed() -> float:
    from tests import orbit_fixture

    return orbit_fixture.SPEED


def test_correct_position_undoes_the_shift(product, centre):
    towards_satellite = (fx.LOOK + 180) % 360
    true_lat, true_lon = product.transformer.rowcol_to_latlon(centre)[0]
    shift = product.doppler_pixel_shift(centre, SPEED, towards_satellite)
    seen_lat, seen_lon = product.transformer.rowcol_to_latlon(numpy.add(centre, shift))[0]
    lat, lon = product.correct_position(seen_lat, seen_lon, SPEED, towards_satellite)
    assert (lat, lon) == pytest.approx((true_lat, true_lon), abs=1e-5)


def test_stored_geometry_keeps_the_sar_methods(product, centre):
    stored = satimg.SAROrbitGeometry.from_dict(json.loads(json.dumps(product.geometry.to_dict())))
    assert (stored.height, stored.width) == (fx.DEBURSTED_HEIGHT, fx.WIDTH)
    assert stored.doppler_azimuth_shift_m(centre, SPEED, 10.0) == pytest.approx(
        product.doppler_azimuth_shift_m(centre, SPEED, 10.0)
    )


# -- connector ----------------------------------------------------------------
def test_connector_searches_asf_for_iw_slc(monkeypatch):
    from satimg.connectors import asf_connector

    seen = {}

    class Reply:
        def raise_for_status(self):
            pass

        def json(self):
            return {"features": [{"properties": {"sceneName": "S1B_X", "url": "https://asf/S1B_X.zip"}}]}

    monkeypatch.setattr(asf_connector.requests, "get", lambda url, params, timeout: seen.update(params=params) or Reply())
    connector = get_connector("sentinel-1-slc-asf")
    assert isinstance(connector, Sentinel1SLCASFConnector)
    items = connector.search(ids=["S1B_X"], platform="S1B")
    assert (seen["params"]["dataset"], seen["params"]["processingLevel"], seen["params"]["beamMode"]) == (
        "SENTINEL-1", "SLC", "IW",
    )
    assert items[0]["assets"]["data"]["href"] == "https://asf/S1B_X.zip"


def test_cdse_connector_asks_for_iw_slc():
    from satimg.products.sentinel1.slc.sentinel1_slc_connector import Sentinel1SLCConnector

    connector = get_connector("sentinel-1-slc")
    assert isinstance(connector, Sentinel1SLCConnector)
    assert (connector.collection, connector.product_type) == ("sentinel-1-slc", "IW_SLC__1S")


# -- native frame (as for the GRD): rows run along the platform heading, samples along the look ---------
def _angle_diff(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def test_heading_in_image_follows_the_swath_frame(product, centre):
    # an angle in pixel space: the 1.1 degrees of UTM grid convergence at the fixture's longitude show up
    # as ~4 degrees, as a pixel is 14 m along the track and ~4 m across it (a GRD's are square)
    platform = product.metadata.attrs["platform_heading"] % 360.0
    for offset, image in ((0.0, 180.0), (180.0, 0.0), (90.0, 90.0), (-90.0, 270.0)):
        got = product.heading_in_image(centre, (platform + offset) % 360.0)
        assert _angle_diff(got, image) == pytest.approx(0.0, abs=5.0)
    for heading in (0.0, 73.0, 190.0, 300.0):
        image = product.heading_in_image(centre, heading)
        assert _angle_diff(product.heading_from_image(centre, image), heading) == pytest.approx(0.0, abs=1e-6)


def test_the_doppler_shift_runs_along_the_rows(product, centre):
    towards_satellite = (fx.LOOK + 180) % 360
    d_row, d_col = product.doppler_pixel_shift(centre, SPEED, towards_satellite)
    spacing = product.metadata.attrs["azimuth_pixel_spacing"]
    assert d_row > 0 and abs(d_col) < 0.1 * d_row  # a closing target, later in azimuth time (the same anisotropy)
    assert d_row == pytest.approx(product.doppler_azimuth_shift_m(centre, SPEED, towards_satellite) / spacing, rel=0.05)


# -- bursts: stacked without overlap in the image, overlapping in time ---------------------------------
def _metres(a, b):
    from pyproj import Geod

    return Geod(ellps="WGS84").inv(a[1], a[0], b[1], b[0])[2]


def test_lines_advance_at_their_true_spacing_across_the_stack(stacked):
    # a burst's lines are DY apart on the ground; the next burst starts only (lines - overlap) line-times on
    t = stacked.transformer
    col = fx.WIDTH // 2
    per_line = fx.DY_PER_ROW
    for burst in range(fx.BURSTS):
        first, last = burst * fx.LINES_PER_BURST, (burst + 1) * fx.LINES_PER_BURST - 1
        span = _metres(t.rowcol_to_latlon((first, col))[0], t.rowcol_to_latlon((last, col))[0])
        assert span == pytest.approx((last - first) * per_line, rel=2e-3)
    a = t.rowcol_to_latlon((0, col))[0]
    b = t.rowcol_to_latlon((fx.LINES_PER_BURST, col))[0]  # the second burst's first line
    assert _metres(a, b) == pytest.approx((fx.LINES_PER_BURST - fx.OVERLAP) * per_line, rel=2e-3)


def test_the_overlap_is_one_ground_strip_seen_by_two_bursts(stacked):
    # line 299 (the first burst's last) and line 329 (the second's 30th) were imaged at the same time
    t = stacked.transformer
    last_of_first = t.rowcol_to_latlon((fx.LINES_PER_BURST - 1, 500))[0]
    same_in_second = t.rowcol_to_latlon((fx.LINES_PER_BURST + fx.OVERLAP - 1, 500))[0]
    assert _metres(last_of_first, same_in_second) < 1.0


def test_a_point_is_placed_in_the_burst_nearest_its_middle(stacked):
    t = stacked.transformer
    # the middle of the overlap is where the choice changes sides
    for row in (10, 150, 449, 700):  # inside a burst's own part: the same row comes back (the inverse's
        # continuous coordinates put a pixel's centre half a pixel on)
        assert t.latlon_to_rowcol(t.rowcol_to_latlon((row, 400)))[0, 0] == pytest.approx(row + 0.5, abs=0.1)
    row = fx.LINES_PER_BURST - 1  # in the overlap: the second burst's copy of the same ground
    back = t.latlon_to_rowcol(t.rowcol_to_latlon((row, 400)))[0, 0]
    assert back == pytest.approx(row + fx.OVERLAP + 0.5, abs=0.1)


def test_the_stored_geometry_keeps_the_burst_transformer(stacked):
    from satimg.transform.burst_transformer import BurstTransformer
    from satimg.transform.transformer_factory import load_transformer

    assert isinstance(stacked.transformer, BurstTransformer)
    again = load_transformer(json.loads(json.dumps(stacked.transformer.to_dict())))
    assert isinstance(again, BurstTransformer)
    rc = numpy.array([[5.0, 30.0], [440.0, 700.0], [820.0, 900.0]])
    numpy.testing.assert_allclose(again.rowcol_to_latlon(rc), stacked.transformer.rowcol_to_latlon(rc), atol=1e-9)
    ll = stacked.transformer.rowcol_to_latlon(rc)
    numpy.testing.assert_allclose(again.latlon_to_rowcol(ll), stacked.transformer.latlon_to_rowcol(ll), atol=1e-6)


# -- coalesced bursts: one continuous image, each line at its own line-time ---------------------------------
def _bright(product):
    return int((abs(product.raw.sel(band="VV").values) ** 2 > fx.SHIP_POWER / 2).sum())


def test_the_stacked_image_holds_an_overlap_ship_twice_the_default_once(product, stacked):
    assert stacked.shape == (2, fx.HEIGHT, fx.WIDTH)
    assert stacked.metadata.attrs["deburst"] is False and product.metadata.attrs["deburst"] is True
    assert _bright(stacked) == 9 * 3  # the ship, and the other twice
    assert _bright(product) == 9 * 2  # the overlap one's copies coalesced; its pixels intact across the seam


def test_the_default_raw_is_lazy(product):
    assert product.raw.chunks is not None


def test_lines_advance_at_their_true_spacing_across_the_whole_image(product):
    t = product.transformer
    col = fx.WIDTH // 2
    rows = numpy.arange(0, fx.DEBURSTED_HEIGHT, 30)
    points = t.rowcol_to_latlon(numpy.column_stack((rows, numpy.full(len(rows), col))))
    steps = [_metres(a, b) for a, b in zip(points[:-1], points[1:])]
    assert steps == pytest.approx([30 * fx.DY_PER_ROW] * len(steps), rel=2e-3)  # no jump where the bursts were joined


def test_a_pixel_geolocates_as_it_did_in_its_burst(product, stacked):
    for coalesced, (row, col) in (
        (fx.SHIP_DEBURSTED, fx.SHIP),
        (fx.OVERLAP_SHIP_DEBURSTED, fx.OVERLAP_SHIPS[0]),
        (fx.OVERLAP_SHIP_DEBURSTED, fx.OVERLAP_SHIPS[1]),  # the same ground in the next burst
    ):
        a = product.transformer.rowcol_to_latlon(coalesced)[0]
        b = stacked.transformer.rowcol_to_latlon((row, col))[0]
        assert _metres(a, b) < 1.0


def test_a_ship_is_found_where_the_transformer_puts_it(product):
    for row, col in (fx.SHIP_DEBURSTED, fx.OVERLAP_SHIP_DEBURSTED):
        lat, lon = product.transformer.rowcol_to_latlon((row, col))[0]
        back = product.transformer.latlon_to_rowcol((lat, lon))[0]
        assert tuple(back) == pytest.approx((row + 0.5, col + 0.5), abs=0.1)
        assert abs(product.raw.sel(band="VV").values[row, col]) ** 2 == pytest.approx(fx.SHIP_POWER, rel=1e-2)


def test_the_metadata_grid_is_on_the_coalesced_lines(product):
    last = fx.DEBURSTED_HEIGHT - 1
    assert product.metadata.incidence_angle.at((last, fx.WIDTH - 1)) == pytest.approx(fx.INCIDENCE_0 + 0.01 * (fx.WIDTH - 1))


def test_the_coalesced_transformer_is_stored_as_a_plain_grid(product):
    from satimg.transform.gcp_transformer import GCPTransformer
    from satimg.transform.transformer_factory import load_transformer

    again = load_transformer(json.loads(json.dumps(product.transformer.to_dict())))
    assert isinstance(product.transformer, GCPTransformer) and isinstance(again, GCPTransformer)


def test_the_doppler_shift_is_the_same_coalesced(product, stacked):
    towards_satellite = (fx.LOOK + 180) % 360
    a = product.doppler_pixel_shift(fx.SHIP_DEBURSTED, SPEED, towards_satellite)
    b = stacked.doppler_pixel_shift(fx.SHIP, SPEED, towards_satellite)
    assert a == pytest.approx(b, abs=0.05)


# -- the plan, with the fractional burst starts of a real product ---------------------------------------
def test_plan_takes_each_line_from_the_nearest_burst_at_the_nearest_line():
    from satimg.readers import deburst as module

    starts, lines = [0.0, 1341.7, 2683.4, 4025.1], 1500
    stack = xarray.DataArray(
        numpy.concatenate([s + numpy.arange(lines) for s in starts])[None, :, None],
        dims=("band", "y", "x"), coords={"y": numpy.arange(lines * len(starts)) + 0.5, "x": [0.5]},
    )
    out = module.deburst(stack, starts, lines)
    assert out.sizes["y"] == module.height(starts, lines) == 4025 + 1500
    time = out.values[0, :, 0]  # each output line's own line-time
    assert numpy.abs(time - numpy.arange(len(time))).max() <= 0.5 + 1e-9
    runs = module.plan(starts, lines)
    assert [b for b, _, _ in runs] == [0, 1, 2, 3]
    assert sum(n for _, _, n in runs) == len(time) and [f for _, f, _ in runs][0] == 0


# -- de-swathing ----------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def merged(safe):
    """What ``satimg.open`` gives: every swath, merged."""
    with satimg.open(str(safe)) as p:
        yield p


def test_the_default_is_every_swath_merged(merged, safe):
    assert isinstance(merged, Sentinel1SLC) and merged.metadata.attrs["deswath"] is True
    for kwargs in ({"swath": "IW2"}, {"deburst": False}, {"deswath": False}):
        with Sentinel1SLC(open_source(str(safe)), **kwargs) as p:
            assert p.metadata.attrs["deswath"] is False and "+" not in p.swath


def test_deswath_is_one_image_of_every_swath(merged):
    assert (merged.swath, merged.swaths) == ("IW1+IW2", ["IW1", "IW2"])
    assert merged.shape == (2, fx.MERGED_HEIGHT, fx.MERGED_WIDTH)
    assert merged.raw.dtype == numpy.complex64 and list(merged.raw.band.values) == ["VV", "VH"]
    assert merged.raw.chunks is not None
    assert merged.metadata.attrs["swaths"] == ["IW1", "IW2"]


def test_deswath_places_each_swaths_ship_where_it_was(merged):
    vv = merged.raw.sel(band="VV")
    for row, col in (fx.SHIP_DEBURSTED, fx.IW2_SHIP_MERGED):
        assert abs(vv.values[row, col]) ** 2 == pytest.approx(fx.SHIP_POWER, rel=1e-2)


def test_deswath_seams_the_valid_overlap_in_the_middle(merged):
    row = fx.DEBURSTED_HEIGHT // 2 + fx.IW2_LINES  # lines both swaths cover
    power = abs(merged.raw.sel(band="VV").values[row]) ** 2
    assert power[fx.SEAM - 1] == pytest.approx(fx.SEA_POWER, rel=1e-2)  # IW1's
    assert power[fx.SEAM] == pytest.approx(fx.OVERLAP_POWER, rel=1e-2)  # IW2's
    assert power[fx.IW2_COLS - 1] == pytest.approx(fx.SEA_POWER, rel=1e-2)


def test_deswath_has_no_invalid_band_where_swaths_meet(merged):
    """Each swath's range is padded with zeros: the seam must lie where both hold data, not in the padding."""
    power = abs(merged.raw.sel(band="VV").values[fx.IW2_LINES + 30: fx.DEBURSTED_HEIGHT - 30]) ** 2
    assert (power > 0).all()  # no column of the whole merged width is zero over the lines both swaths cover


def test_deswath_leaves_zero_where_a_swath_starts_late(merged):
    vv = merged.raw.sel(band="VV").values
    assert not vv[: fx.IW2_LINES, fx.WIDTH:].any()  # IW2 began IW2_LINES line-times after IW1
    assert vv[fx.IW2_LINES + 1, fx.WIDTH:].any()
    assert not vv[fx.DEBURSTED_HEIGHT:, : fx.IW2_COLS].any()  # and ended as many after it


def test_deswath_geolocates_a_pixel_as_it_did_in_its_swath(merged, safe):
    with Sentinel1SLC(open_source(str(safe)), swath="IW2", deburst=False) as iw2:
        a = merged.transformer.rowcol_to_latlon(fx.IW2_SHIP_MERGED)[0]
        b = iw2.transformer.rowcol_to_latlon(fx.IW2_SHIP)[0]
        assert _metres(a, b) < 1.0
    with Sentinel1SLC(open_source(str(safe)), deburst=False) as iw1:
        a = merged.transformer.rowcol_to_latlon(fx.SHIP_DEBURSTED)[0]
        b = iw1.transformer.rowcol_to_latlon(fx.SHIP)[0]
        assert _metres(a, b) < 1.0


def test_deswath_lines_and_samples_advance_at_their_true_spacing_across_the_swaths(merged):
    t = merged.transformer
    cols = numpy.arange(100, fx.MERGED_WIDTH - 100, 100)
    row = fx.DEBURSTED_HEIGHT // 2
    points = t.rowcol_to_latlon(numpy.column_stack((numpy.full(len(cols), row), cols)))
    steps = [_metres(a, b) for a, b in zip(points[:-1], points[1:])]
    assert steps == pytest.approx([100 * fx.DX_PER_COL] * len(steps), rel=5e-3)  # no jump at the seam
    rows = numpy.arange(0, fx.MERGED_HEIGHT, 30)
    points = t.rowcol_to_latlon(numpy.column_stack((rows, numpy.full(len(rows), fx.WIDTH))))
    steps = [_metres(a, b) for a, b in zip(points[:-1], points[1:])]
    assert steps == pytest.approx([30 * fx.DY_PER_ROW] * len(steps), rel=2e-3)


def test_deswath_metadata_is_on_the_merged_grid(merged):
    far = fx.MERGED_WIDTH - 1
    assert merged.metadata.incidence_angle.at((fx.MERGED_HEIGHT - 1, far)) == pytest.approx(
        fx.INCIDENCE_0 + 0.01 * (far - fx.IW2_COLS), abs=0.02
    )
    assert merged.metadata.incidence_angle.at((fx.SHIP_DEBURSTED[0], 0)) == pytest.approx(fx.INCIDENCE_0)


def test_deswath_ship_is_found_where_the_transformer_puts_it(merged):
    lat, lon = merged.transformer.rowcol_to_latlon(fx.IW2_SHIP_MERGED)[0]
    back = merged.transformer.latlon_to_rowcol((lat, lon))[0]
    assert tuple(back) == pytest.approx((fx.IW2_SHIP_MERGED[0] + 0.5, fx.IW2_SHIP_MERGED[1] + 0.5), abs=0.1)


def test_deswath_visual_and_patches(merged):
    assert merged.visual.shape == (1, fx.MERGED_HEIGHT, fx.MERGED_WIDTH)
    row, col = fx.IW2_SHIP_MERGED
    patch = next(merged.patches_at([(col, row)], 32))  # across the swath's whole image, from its far swath
    assert patch.visual.values[0, 16, 16] > 240 and patch.raw.dtype == numpy.complex64


def test_deswath_refuses_a_swath_or_the_stacked_image(safe):
    with pytest.raises(ValueError, match="swath="):
        Sentinel1SLC(open_source(str(safe)), swath="IW1", deswath=True)
    with pytest.raises(ValueError, match="deburst"):
        Sentinel1SLC(open_source(str(safe)), deburst=False, deswath=True)


# -- the layout, with a real product's fractional offsets -------------------------------------------------
def test_layout_rounds_each_swath_to_the_nearest_line_and_sample():
    from satimg.readers import deswath as module

    import datetime

    spacing, dt = 2.33, 0.002055556
    t0 = datetime.datetime(2026, 8, 1)
    rows, cols = module.layout(
        [t0 + datetime.timedelta(seconds=s) for s in (0.0, 0.0031, 0.0062)], [0.005, 0.005 + 1000.4 * 2 * spacing / module.LIGHT_SPEED, 0.005 + 2000.6 * 2 * spacing / module.LIGHT_SPEED], dt, spacing
    )
    assert rows == [0, 2, 3] and cols == [0, 1000, 2001]


def test_strips_split_the_valid_overlap_in_the_middle():
    from satimg.readers import deswath as module

    cols, widths = [0, 900, 1800], [1000, 1000, 1000]
    assert module.strips(cols, widths, [(0, 1000)] * 3) == [(0, 950), (950, 1850), (1850, 2800)]
    # padded at the ends: the seams are in the middle of what both hold, not of the image overlap
    valid = [(100, 980), (50, 950), (120, 950)]
    assert module.strips(cols, widths, valid) == [(0, 965), (965, 1885), (1885, 2800)]
    assert module.strips([1800, 0, 900], widths, [valid[2], valid[0], valid[1]]) == [(1885, 2800), (0, 965), (965, 1885)]


# -- metadata and geocoding survive the debursting and the de-swathing ------------------------------------
def _ground(stacked, row, col):
    return stacked.transformer.rowcol_to_latlon((row, col))[0]


def _fields_at(p, latlon):
    rc = tuple(p.transformer.latlon_to_rowcol(latlon)[0])
    return {n: float(getattr(p.metadata, n).at(rc)) for n in ("incidence_angle", "elevation_angle", "slant_range_time", "height")}


def test_the_fields_are_the_stacked_swaths_on_the_same_ground(stacked, product):
    for row, col in ((100, 100), (450, 512), (800, 900)):
        ground = _ground(stacked, row, col)
        assert _fields_at(product, ground) == pytest.approx(_fields_at(stacked, ground), rel=1e-6)


def test_the_merged_fields_are_each_swaths_own_on_the_same_ground(merged, product, safe):
    """Near a seam too: a cell on the near side of it is the swath's own, not interpolated towards the next swath."""
    with Sentinel1SLC(open_source(str(safe)), swath="IW2") as iw2:
        for p, (row, col) in ((product, (400, 900)), (product, (200, fx.SEAM - 5)), (iw2, (400, fx.SEAM - fx.IW2_COLS + 5)), (iw2, (400, 800))):
            ground = p.transformer.rowcol_to_latlon((row, col))[0]
            assert _fields_at(merged, ground) == pytest.approx(_fields_at(p, ground), rel=2e-3)


def test_first_line_and_burst_times_are_kept(product, stacked, merged):
    import datetime

    def at(iso):
        return datetime.datetime.fromisoformat(iso)

    for p in (product, stacked):
        assert at(p.metadata.attrs["first_line_time"]) == fx.START
        assert len(p.metadata.attrs["burst_times"]) == fx.BURSTS
    assert at(merged.metadata.attrs["first_line_time"]) == fx.START  # IW2 started later
    assert "burst_times" not in merged.metadata.attrs and "lines_per_burst" not in merged.metadata.attrs
    iw2 = merged.metadata.attrs["by_swath"]["IW2"]
    assert at(iw2["first_line_time"]) == fx.START + datetime.timedelta(seconds=fx.IW2_LINES * fx.LINE_TIME)


def test_the_merged_metadata_keeps_each_swaths_own_and_where_it_sits(merged):
    by = merged.metadata.attrs["by_swath"]
    assert list(by) == ["IW1", "IW2"]
    assert (by["IW1"]["row"], by["IW1"]["col"], by["IW2"]["row"], by["IW2"]["col"]) == (0, 0, fx.IW2_LINES, fx.IW2_COLS)
    assert by["IW1"]["supplies"] == [0, fx.SEAM] and by["IW2"]["supplies"] == [fx.SEAM, fx.MERGED_WIDTH]
    assert by["IW2"]["valid_samples"] == [fx.IW2_PAD, fx.WIDTH]
    for swath in by.values():
        assert swath["lines_per_burst"] == fx.LINES_PER_BURST and swath["burst_count"] == fx.BURSTS
        assert len(swath["burst_times"]) == fx.BURSTS and swath["height"] == fx.DEBURSTED_HEIGHT and swath["width"] == fx.WIDTH
    assert by["IW1"]["incidence_angle_mid_swath"] == fx.INCIDENCE_0 and by["IW2"]["incidence_angle_mid_swath"] == fx.IW2_MID_INCIDENCE
    assert by["IW1"]["azimuth_pixel_spacing"] == fx.AZIMUTH_SPACING and by["IW2"]["azimuth_pixel_spacing"] == fx.IW2_AZIMUTH_SPACING
    assert all("swath" not in swath for swath in by.values())
    attrs = merged.metadata.attrs  # the scalars are the swath in the middle of the merged image: IW1 here
    assert attrs["azimuth_pixel_spacing"] == fx.AZIMUTH_SPACING and attrs["range_pixel_spacing"] == fx.RANGE_SPACING
    assert attrs["incidence_angle_mid_swath"] == fx.INCIDENCE_0
    assert attrs["pass"] == "Ascending" and attrs["orbit"]


@pytest.mark.parametrize("which", ["product", "merged"])
def test_the_stored_geometry_round_trips_as_json(which, request):
    from satimg.sar_orbit_geometry import SAROrbitGeometry

    p = request.getfixturevalue(which)
    stored = json.loads(json.dumps(p.geometry.to_dict()))
    again = SAROrbitGeometry.from_dict(stored)
    assert again.metadata.attrs == json.loads(json.dumps(p.metadata.attrs))
    for row, col in ((100, 100), (450, 512), (700, 900)):
        a, b = p.transformer.rowcol_to_latlon((row, col))[0], again.transformer.rowcol_to_latlon((row, col))[0]
        assert _metres(a, b) < 1e-3
        assert again.metadata.incidence_angle.at((row, col)) == pytest.approx(p.metadata.incidence_angle.at((row, col)))
    lat, lon = p.transformer.rowcol_to_latlon((450, 512))[0]
    assert again.correct_position(lat, lon, SPEED, 40.0) == pytest.approx(p.correct_position(lat, lon, SPEED, 40.0))
    assert again.shape == p.geometry.shape if hasattr(again, "shape") else (again.height, again.width) == p.shape[1:]


def test_a_merged_patch_samples_its_metadata(merged):
    row, col = fx.IW2_SHIP_MERGED
    patch = next(merged.patches_at([(col, row)], 32))
    assert patch.meta.sample()["incidence_angle"] == pytest.approx(merged.metadata.incidence_angle.at((row, col)), abs=0.1)


# -- one burst as acquired, and the loop over every burst and swath ----------------------------------------
def _burst(safe, swath, b):
    return Sentinel1SLC(open_source(str(safe)), swath=swath, burst=b)


def test_a_burst_is_its_lines_of_the_stacked_image(safe, stacked):
    with _burst(safe, "IW1", 1) as b:
        assert b.shape == (2, fx.LINES_PER_BURST, fx.WIDTH) and b.swath == "IW1"
        first = fx.LINES_PER_BURST
        numpy.testing.assert_array_equal(b.raw.values, stacked.raw.isel(y=slice(first, first + fx.LINES_PER_BURST)).values)
        assert list(b.raw.y.values[:2]) == [0.5, 1.5]
        assert b.raw.chunks is not None


def test_a_burst_geolocates_as_it_did_in_the_stacked_image(safe, stacked):
    for swath_burst in range(fx.BURSTS):
        with _burst(safe, "IW1", swath_burst) as b:
            for row, col in ((0, 10), (150, 512), (fx.LINES_PER_BURST - 1, 900)):
                a = b.transformer.rowcol_to_latlon((row, col))[0]
                s = stacked.transformer.rowcol_to_latlon((swath_burst * fx.LINES_PER_BURST + row, col))[0]
                assert _metres(a, s) < 1.0
                back = b.transformer.latlon_to_rowcol(a)[0]
                assert tuple(back) == pytest.approx((row + 0.5, col + 0.5), abs=0.1)


def test_two_bursts_geolocate_their_overlap_to_the_same_ground(safe):
    (r0, c0), (r1, c1) = fx.OVERLAP_SHIPS
    with _burst(safe, "IW1", 0) as b0, _burst(safe, "IW1", 1) as b1:
        a = b0.transformer.rowcol_to_latlon((r0, c0))[0]
        b = b1.transformer.rowcol_to_latlon((r1 - fx.LINES_PER_BURST, c1))[0]
        assert _metres(a, b) < 1.0
        # the ship is in both, at the line each burst imaged it
        assert abs(b0.raw.sel(band="VV").values[r0, c0]) ** 2 == pytest.approx(fx.SHIP_POWER, rel=1e-2)
        assert abs(b1.raw.sel(band="VV").values[r1 - fx.LINES_PER_BURST, c1]) ** 2 == pytest.approx(fx.SHIP_POWER, rel=1e-2)
        # and the point's other burst's pixel is what the transformer finds
        other = b1.transformer.latlon_to_rowcol(a)[0]
        assert tuple(other) == pytest.approx((r1 - fx.LINES_PER_BURST + 0.5, c1 + 0.5), abs=0.1)


def test_a_burst_keeps_the_swaths_metadata_and_its_own_place(safe, product):
    import datetime

    with _burst(safe, "IW1", 2) as b:
        attrs = b.metadata.attrs
        assert attrs["burst"] == 2 and attrs["deburst"] is False and attrs["deswath"] is False
        assert datetime.datetime.fromisoformat(attrs["first_line_time"]) == fx.START + datetime.timedelta(
            seconds=2 * (fx.LINES_PER_BURST - fx.OVERLAP) * fx.LINE_TIME
        )
        assert attrs["burst_count"] == fx.BURSTS and len(attrs["burst_times"]) == fx.BURSTS
        for key in ("incidence_angle_mid_swath", "azimuth_pixel_spacing", "range_pixel_spacing", "polarisations", "orbit", "pass",
                    "azimuth_time_interval", "lines_per_burst", "slant_range_time", "valid_samples"):
            assert attrs[key] == product.metadata.attrs[key]
        assert attrs["row"] == 2 * (fx.LINES_PER_BURST - fx.OVERLAP)
        ground = b.transformer.rowcol_to_latlon((100, 400))[0]
        assert _fields_at(b, ground) == pytest.approx(_fields_at(product, ground), rel=1e-6)


def test_the_bursts_supply_the_deburst_image_once_each_line(safe, product):
    runs = []
    for b in range(fx.BURSTS):
        with _burst(safe, "IW1", b) as unit:
            runs.append(tuple(unit.metadata.attrs["supplies"]))
    assert runs[0][0] == 0 and runs[-1][1] == fx.DEBURSTED_HEIGHT
    assert all(a[1] == b[0] for a, b in zip(runs, runs[1:]))  # no gap, no line twice
    # a burst's lines are the deburst swath's, shifted by where the burst starts
    with _burst(safe, "IW1", 1) as unit:
        first, stop = unit.metadata.attrs["supplies"]
        row = unit.metadata.attrs["row"]
        mine = unit.raw.isel(y=slice(first - row, stop - row)).values
        numpy.testing.assert_array_equal(mine, product.raw.isel(y=slice(first, stop)).values)


def test_a_burst_geometry_round_trips_and_corrects_a_position(safe):
    from satimg.sar_orbit_geometry import SAROrbitGeometry

    with _burst(safe, "IW2", 1) as b:
        again = SAROrbitGeometry.from_dict(json.loads(json.dumps(b.geometry.to_dict())))
        a, c = b.transformer.rowcol_to_latlon((120, 300))[0], again.transformer.rowcol_to_latlon((120, 300))[0]
        assert _metres(a, c) < 1e-3
        lat, lon = a
        assert again.correct_position(lat, lon, SPEED, 40.0) == pytest.approx(b.correct_position(lat, lon, SPEED, 40.0))
        assert b.terrain_transformer.rowcol_to_latlon((120, 300))[0] == pytest.approx(a, abs=5e-3)  # the layover moves it by tens of metres
        assert b.visual.shape[1:] == (fx.LINES_PER_BURST, fx.WIDTH)
        patch = next(b.patches_at([(300, 120)], 32))
        assert patch.meta.sample()["incidence_angle"] == pytest.approx(b.metadata.incidence_angle.at((120, 300)), abs=0.1)


def test_units_are_every_burst_of_every_swath_in_order(merged, safe):
    seen = []
    for unit in merged.units():
        with unit:
            seen.append((unit.swath, unit.metadata.attrs["burst"]))
            assert unit.shape == (2, fx.LINES_PER_BURST, fx.WIDTH)
    assert seen == [(s, b) for s in fx.SWATHS for b in range(fx.BURSTS)]


def test_units_by_swath_are_the_deburst_swaths(merged, safe):
    shapes = []
    for unit in merged.units(by="swath"):
        with unit:
            shapes.append((unit.swath, unit.shape, unit.metadata.attrs["deburst"]))
    assert shapes == [(s, (2, fx.DEBURSTED_HEIGHT, fx.WIDTH), True) for s in fx.SWATHS]
    with Sentinel1SLC(open_source(str(safe)), swath="IW2") as one:
        assert [u.swath for u in one.units()] == ["IW2"] * fx.BURSTS


def test_a_unit_is_closed_without_closing_the_product(merged):
    for unit in merged.units():
        with unit:
            unit.raw.values  # noqa: B018
    assert merged.raw.isel(band=0, y=0, x=0).values is not None  # the product still reads


def test_a_unit_of_a_burst_is_itself(safe):
    with _burst(safe, "IW1", 0) as b:
        assert list(b.units()) == [b]


def test_burst_argument_errors(safe):
    for kwargs in ({"burst": 3}, {"burst": -1}):
        with pytest.raises(ValueError, match="no burst"):
            Sentinel1SLC(open_source(str(safe)), swath="IW1", **kwargs)
    for kwargs in ({"deswath": True}, {"deburst": True}):
        with pytest.raises(ValueError, match="burst="):
            Sentinel1SLC(open_source(str(safe)), swath="IW1", burst=0, **kwargs)
    with pytest.raises(ValueError, match="by is"):
        next(Sentinel1SLC(open_source(str(safe)), deswath=False).units(by="line"))
