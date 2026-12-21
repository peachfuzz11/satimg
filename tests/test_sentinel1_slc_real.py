"""Sentinel-1 SLC against a real scene: ``S1D_IW_SLC__1SDV_20260531T235608...`` cut down by ``tests/minify_slc.py`` -- its
real annotations (geolocation grid, bursts, valid samples, orbit), pixels zero. What the synthetic SAFE in
``test_sentinel1_slc`` cannot show: a real grid's line times, real offsets and overlaps between swaths."""

from __future__ import annotations

import json

import numpy
import pytest
from pyproj import Geod

import satimg
from satimg.products.sentinel1.slc.sentinel1_slc import Sentinel1SLC
from satimg.source.source_factory import open_source
from tests.conftest import PRODUCT_PATHS

PATH = PRODUCT_PATHS["sentinel1_slc"]
pytestmark = pytest.mark.skipif(not PATH.exists(), reason=f"test product missing: {PATH}")

FIELDS = ("incidence_angle", "elevation_angle", "slant_range_time", "height")
#: where each swath starts in the merged image, from its own first line time and first sample's slant-range time
OFFSETS = {"IW1": (883, 0), "IW2": (0, 19884), "IW3": (465, 43680)}
SEAMS = {"IW1": (0, 21699), "IW2": (21699, 45336), "IW3": (45336, 68703)}


def _metres(a, b) -> float:
    return Geod(ellps="WGS84").inv(a[1], a[0], b[1], b[0])[2]


@pytest.fixture(scope="module")
def merged():
    with satimg.open(str(PATH)) as p:
        yield p


@pytest.fixture(scope="module")
def stacked():
    with Sentinel1SLC(open_source(str(PATH)), merge=False) as p:
        yield p


def test_merged_is_one_lazy_image_of_the_three_swaths(merged):
    assert isinstance(merged, Sentinel1SLC) and merged.swaths == ["IW1", "IW2", "IW3"]
    assert merged.shape == (2, 16744, 68703) and merged.raw.chunks is not None
    by = merged.metadata.attrs["by_swath"]
    assert {n: (v["row"], v["col"]) for n, v in by.items()} == OFFSETS
    assert {n: tuple(v["supplies"]) for n, v in by.items()} == SEAMS
    assert {n: v["burst_count"] for n, v in by.items()} == {"IW1": 11, "IW2": 12, "IW3": 12}


def test_stacked_is_the_swaths_one_after_another(stacked):
    assert stacked.shape == (2, 52894, 25993) and stacked.raw.chunks is not None
    by = stacked.metadata.attrs["by_swath"]
    assert [by[n]["row"] for n in stacked.swaths] == [0, 16522, 34678]
    assert [by[n]["width"] for n in stacked.swaths] == [22179, 25993, 25023]


def test_the_metadata_grid_has_no_holes_and_the_swaths_incidences_differ(merged, stacked):
    """The grid of a real product, where the points of a grid line are a tenth of a line apart in time."""
    for p in (merged, stacked):
        for name in FIELDS:
            values = numpy.asarray(p.geometry.to_dict()["fields"][name]["values"], dtype=float)
            assert not numpy.isnan(values).any(), name
    by = merged.metadata.attrs["by_swath"]
    mids = [by[n]["incidence_angle_mid_swath"] for n in merged.swaths]
    assert mids == pytest.approx([33.16, 38.65, 43.34], abs=0.05)
    for n, (row, col) in {"IW1": (1000, 1000), "IW2": (1000, 30000), "IW3": (1000, 52680)}.items():
        assert float(merged.metadata.incidence_angle.at((row, col))) == pytest.approx(by[n]["incidence_angle_mid_swath"], abs=6)


def test_merged_and_stacked_agree_on_the_ground_and_the_fields(merged, stacked):
    by_s, by_m = stacked.metadata.attrs["by_swath"], merged.metadata.attrs["by_swath"]
    for n in stacked.swaths:
        for r, c in ((400, 5000), (900, 12000), (1300, 15000)):  # the first burst, which is the deburst image's own lines; inside each swath's strip, far from a seam
            rc = (by_s[n]["row"] + r, c)
            ground = stacked.transformer.rowcol_to_latlon(rc)[0]
            mrc = tuple(merged.transformer.latlon_to_rowcol(ground)[0])
            assert _metres(ground, merged.transformer.rowcol_to_latlon(numpy.subtract(mrc, 0.5))[0]) < 1.0  # a point is a pixel's centre, +0.5
            assert mrc[1] == pytest.approx(by_m[n]["col"] + c + 0.5, abs=3) and mrc[0] == pytest.approx(by_m[n]["row"] + r + 0.5, abs=8)
            for f in ("incidence_angle", "elevation_angle", "slant_range_time"):
                a, b = float(getattr(stacked.metadata, f).at(rc)), float(getattr(merged.metadata, f).at(mrc))
                assert b == pytest.approx(a, rel=1e-3)


@pytest.mark.parametrize("which", ["merged", "stacked"])
def test_the_geometry_round_trips_and_a_point_comes_back(which, request):
    p = request.getfixturevalue(which)
    again = satimg.SAROrbitGeometry.from_dict(json.loads(json.dumps(p.geometry.to_dict())))
    by = p.metadata.attrs["by_swath"]
    for n in p.swaths:
        rc = (by[n]["row"] + 600, by[n]["col"] + 8000)
        ll = p.transformer.rowcol_to_latlon(rc)[0]
        assert _metres(ll, again.transformer.rowcol_to_latlon(rc)[0]) < 1e-3
        back = p.transformer.latlon_to_rowcol(ll)[0]
        assert tuple(back) == pytest.approx((rc[0] + 0.5, rc[1] + 0.5), abs=1.0)
        assert again.correct_position(*ll, 7.5, 40.0) == pytest.approx(p.correct_position(*ll, 7.5, 40.0))


def test_a_window_reads_with_its_metadata(merged, stacked):
    for p, (row, col) in ((merged, (8000, 30000)), (stacked, (20000, 5000))):
        patch = next(p.patches_at([(col, row)], 64))
        assert patch.raw.shape == (2, 64, 64) and patch.raw.dtype == numpy.complex64
        assert set(patch.meta.sample()) == set(FIELDS)
        assert not any(numpy.isnan(list(patch.meta.sample().values())))
