import numpy

from satimg.geoid import geoid_height


def test_matches_known_egm96_values():
    # EGM96: +17.16 m at (0, 0); the Indian Ocean low is about -100 m
    assert abs(float(geoid_height(0.0, 0.0)) - 17.16) < 0.5
    assert float(geoid_height(-5.0, 78.0)) < -90


def test_is_smooth_across_the_antimeridian_and_takes_arrays():
    assert abs(float(geoid_height(10.0, 179.999)) - float(geoid_height(10.0, -179.999))) < 0.1
    out = geoid_height(numpy.array([[10.0, 11.0]]), numpy.array([[20.0, 21.0]]))
    assert out.shape == (1, 2)
