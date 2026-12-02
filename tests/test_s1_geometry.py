import json

import numpy
import pytest

from satimg import SAROrbitGeometry


@pytest.fixture(scope="module")
def stored(sentinel1_iw):
    # through JSON, the way an app would persist it
    return json.loads(json.dumps(sentinel1_iw.geometry.to_dict()))


@pytest.fixture(scope="module")
def geometry(stored):
    return SAROrbitGeometry.from_dict(stored)


def _rowcols(product):
    h, w = product.height, product.width
    return numpy.array([(h // 4, w // 4), (h // 2, w // 2), (3 * h // 4, 3 * w // 4)])


def test_round_trips_through_dict(geometry, stored):
    assert geometry.to_dict() == stored


def test_shape_matches(sentinel1_iw, geometry):
    assert (geometry.height, geometry.width) == (sentinel1_iw.height, sentinel1_iw.width)


def test_transformer_matches(sentinel1_iw, geometry):
    rowcols = _rowcols(sentinel1_iw)
    latlons = sentinel1_iw.transformer.rowcol_to_latlon(rowcols)
    numpy.testing.assert_allclose(geometry.transformer.rowcol_to_latlon(rowcols), latlons)
    numpy.testing.assert_allclose(
        geometry.transformer.latlon_to_rowcol(latlons), sentinel1_iw.transformer.latlon_to_rowcol(latlons)
    )


def test_metadata_matches(sentinel1_iw, geometry):
    assert geometry.metadata.fields == sentinel1_iw.metadata.fields
    assert geometry.metadata.attrs == sentinel1_iw.metadata.attrs
    rowcols = _rowcols(sentinel1_iw)
    for name in geometry.metadata.fields:
        numpy.testing.assert_allclose(
            getattr(geometry.metadata, name).at(rowcols), getattr(sentinel1_iw.metadata, name).at(rowcols)
        )
    assert geometry.metadata.incidence_angle.corners() == sentinel1_iw.metadata.incidence_angle.corners()


@pytest.mark.parametrize("heading", [0.0, 73.0, 190.0, 300.0])
def test_sar_geometry_matches(sentinel1_iw, geometry, heading):
    rowcol = tuple(_rowcols(sentinel1_iw)[1])
    assert geometry.doppler_azimuth_shift_m(rowcol, 7.5, heading) == pytest.approx(
        sentinel1_iw.doppler_azimuth_shift_m(rowcol, 7.5, heading)
    )
    assert geometry.doppler_pixel_shift(rowcol, 7.5, heading) == pytest.approx(
        sentinel1_iw.doppler_pixel_shift(rowcol, 7.5, heading)
    )
    assert geometry.heading_to_los(rowcol, heading) == pytest.approx(sentinel1_iw.heading_to_los(rowcol, heading))
    assert geometry.heading_in_image(rowcol, heading) == pytest.approx(
        sentinel1_iw.heading_in_image(rowcol, heading)
    )
    assert geometry.heading_from_image(rowcol, heading) == pytest.approx(
        sentinel1_iw.heading_from_image(rowcol, heading)
    )
    lat, lon = sentinel1_iw.transformer.rowcol_to_latlon(rowcol)[0]
    assert geometry.correct_position(lat, lon, 7.5, heading) == pytest.approx(
        sentinel1_iw.correct_position(lat, lon, 7.5, heading)
    )


def test_vectorised_doppler_shift(sentinel1_iw, geometry):
    rowcols = _rowcols(sentinel1_iw)
    shifts = geometry.doppler_azimuth_shift_m(rowcols, 7.5, 73.0)
    assert shifts.shape == (len(rowcols),)
    for rowcol, shift in zip(rowcols, shifts):
        assert shift == pytest.approx(geometry.doppler_azimuth_shift_m(tuple(rowcol), 7.5, 73.0))


@pytest.mark.parametrize("which", ["transformer", "terrain_transformer"])
def test_gcp_transformer_passes_through_the_geolocation_grid(sentinel1_iw, which):
    # a thin-plate spline: every grid point comes back exactly (a global polynomial misses them by pixels)
    transformer = getattr(sentinel1_iw, which)
    gcps = transformer._gcps
    latlon = numpy.array([(g.y, g.x) for g in gcps])
    numpy.testing.assert_allclose(transformer.latlon_to_rowcol(latlon), [(g.row, g.col) for g in gcps], atol=1e-3)
    # between two grid points: a sub-pixel position, not a snapped one
    mid = transformer.latlon_to_rowcol(latlon[10:12].mean(0))[0]
    assert abs(mid[1] - round(mid[1])) > 1e-3 or abs(mid[0] - round(mid[0])) > 1e-3


def test_the_default_transformer_is_the_grid_moved_to_where_a_ship_appears(sentinel1_iw):
    from satimg.geoid import geoid_height

    attrs = sentinel1_iw.metadata.attrs
    terrain, default = sentinel1_iw.terrain_transformer._gcps, sentinel1_iw.transformer._gcps
    for g, m, (h, inc) in zip(terrain, default, _heights_and_incidence(sentinel1_iw, terrain), strict=True):
        shift = (h - float(geoid_height(g.y, g.x))) / (numpy.tan(numpy.radians(inc)) * attrs["range_pixel_spacing"])
        assert m.row == g.row and m.col == pytest.approx(g.col + shift, abs=1e-6)
        assert (m.x, m.y) == (g.x, g.y)
    # the stored geometry is the default one
    assert sentinel1_iw.geometry.transformer is sentinel1_iw.transformer
    # a ship at sea comes out in other columns than a point at the grid's own height
    lat, lon = terrain[len(terrain) // 2].y, terrain[len(terrain) // 2].x
    assert abs(sentinel1_iw.transformer.latlon_to_rowcol((lat, lon))[0, 1]
               - sentinel1_iw.terrain_transformer.latlon_to_rowcol((lat, lon))[0, 1]) > 1.0


def _heights_and_incidence(product, gcps):
    rows = [g.row for g in gcps]
    cols = [g.col for g in gcps]
    return zip(product.metadata.height.at(numpy.column_stack((rows, cols))),
               product.metadata.incidence_angle.at(numpy.column_stack((rows, cols))), strict=True)
