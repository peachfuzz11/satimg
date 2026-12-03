from unittest.mock import patch

import numpy
import pytest

from satimg.masks.fishfarm_mask import FishFarmMask
from satimg.masks.land_mask import LandMask
from satimg.masks.platform_mask import PlatformMask
from satimg.masks.port_mask import HarborMask, PortMask, features_in_bbox
from satimg.masks.windfarm_mask import WindfarmMask

# (lat, lon)
COPENHAGEN_CITY_HALL = (55.6757, 12.5694)
SAINT_NAZAIRE = (47.1557, -2.6009)  # wind farm built 2022
VESTERHAV_SYD = (56.1041, 7.961)  # wind farm without a build year
CHINA_TURBINES = (33.16136, 120.80102)  # offshore Jiangsu turbine OSM maps as a point only
JOHAN_SVERDRUP = (58.8361, 2.54862)  # production platform
BJOROYA_SALMON = (64.45463, 10.63072)  # EMODnet salmon farm
CHILE_SALMON = (-45.39506, -72.8679)  # OSM salmon farm
PORT_OF_LOS_ANGELES = (33.74456, -118.26165)
MARINA_DEL_REY = (33.97245, -118.45101)
BILBAO_PORT = (43.34676, -3.06383)  # untagged in OSM, 20 ha or more
NYHAVN = (55.67972, 12.59092)  # untagged in OSM, no port next to it
OPEN_SEA = (45.0, -10.0)


def contains(mask, *points):
    return mask.contains([p[0] for p in points], [p[1] for p in points]).tolist()


@pytest.mark.parametrize("mask", [LandMask(), WindfarmMask(), PortMask(), HarborMask(), PlatformMask(), FishFarmMask()],
                         ids=lambda m: type(m).__name__)
class TestEveryMask:
    def test_a_scalar_point(self, mask):
        assert mask.contains(*OPEN_SEA).shape == ()

    def test_keeps_the_shape(self, mask):
        assert mask.contains(numpy.full((2, 3), 45.0), numpy.full((2, 3), -10.0)).shape == (2, 3)

    def test_no_points(self, mask):
        assert contains(mask) == []


def test_land():
    assert contains(LandMask(), COPENHAGEN_CITY_HALL, OPEN_SEA) == [True, False]


def box(min_lon, min_lat, max_lon, max_lat):
    return {"type": "Polygon", "coordinates": [[[min_lon, min_lat], [max_lon, min_lat], [max_lon, max_lat],
                                                [min_lon, max_lat], [min_lon, min_lat]]]}


class TestCovers:
    def test_a_coastal_scene_is_not_all_land(self):
        assert not LandMask().covers(box(8.6, 52.8, 11.2, 54.4))  # Hamburg, reaching the Elbe estuary

    def test_open_sea(self):
        assert not LandMask().covers(box(3, 55, 5, 56))

    def test_inland_scenes_with_only_rivers_are_all_land(self):
        assert LandMask().covers(box(6.0, 50.3, 8.0, 51.6))  # the Rhine at Cologne

    @patch.object(LandMask, "_contains", side_effect=AssertionError("tested points"))
    def test_cells_all_land_answer_without_testing_points(self, _):
        assert LandMask().covers(box(5, 25, 8, 27))  # the Sahara

    @patch.object(LandMask, "_contains", side_effect=AssertionError("tested points"))
    def test_a_sea_cell_inside_answers_without_testing_points(self, _):
        assert not LandMask().covers(box(3, 55, 5, 56))

    def test_a_small_footprint_cut_by_the_coast(self):
        assert not LandMask().covers(box(12.56, 55.67, 12.62, 55.69))  # Copenhagen and the Øresund

    def test_sea_within_the_margin_counts(self):
        # ending 150 m inland of the North Sea at Noordwijk
        near_coast = box(4.4814, 52.29, 4.5214, 52.31)
        assert LandMask().covers(near_coast, margin=0)
        assert not LandMask().covers(near_coast)

    def test_each_part_of_a_multipolygon(self):
        inland, sea = box(5, 25, 8, 27)["coordinates"], box(3, 55, 5, 56)["coordinates"]
        assert not LandMask().covers({"type": "MultiPolygon", "coordinates": [inland, sea]})
        assert LandMask().covers({"type": "MultiPolygon", "coordinates": [inland]})

    def test_sea_only_outside_the_footprint_doesnt_count(self):
        # a band over land from Utrecht to Emmen, its bounding box taking in the IJsselmeer
        band = {"type": "Polygon", "coordinates": [[[5.10, 52.09], [5.14, 52.09], [6.92, 52.78], [6.88, 52.78],
                                                    [5.10, 52.09]]]}
        assert LandMask().covers(band)
        assert not LandMask().covers(box(5.10, 52.09, 6.92, 52.78))

    def test_beyond_the_antimeridian_is_cut_off(self):
        assert not LandMask().covers(box(179.5, -30, 180.5, -29))


class TestWindfarmMask:
    def test_points_inside_built_farms(self):
        assert contains(WindfarmMask(year=2026), SAINT_NAZAIRE, OPEN_SEA, VESTERHAV_SYD) == [True, False, True]

    def test_farm_built_after_the_year_is_ignored(self):
        assert contains(WindfarmMask(year=2021), SAINT_NAZAIRE, VESTERHAV_SYD) == [False, True]

    def test_turbines_mapped_as_points_count_whatever_the_year(self):
        assert contains(WindfarmMask(year=2000), CHINA_TURBINES) == [True]

    def test_no_year_matches_every_farm(self):
        assert contains(WindfarmMask(), SAINT_NAZAIRE) == [True]


class TestPortsAndHarbors:
    def test_ports(self):
        assert contains(PortMask(), PORT_OF_LOS_ANGELES, MARINA_DEL_REY, OPEN_SEA) == [True, False, False]

    def test_harbors(self):
        assert contains(HarborMask(), PORT_OF_LOS_ANGELES, MARINA_DEL_REY, OPEN_SEA) == [False, True, False]

    def test_untagged_areas_take_their_kind_from_size_and_neighbours(self):
        assert contains(PortMask(), BILBAO_PORT, NYHAVN) == [True, False]
        assert contains(HarborMask(), BILBAO_PORT, NYHAVN) == [False, True]

    def test_features_in_bbox(self):
        names = [f["properties"]["name"] for f in features_in_bbox(-118.5, 33.7, -118.2, 34.0)]
        assert "Port of Los Angeles" in names
        assert "Marina del Rey" in names

    def test_open_sea_has_no_features(self):
        assert features_in_bbox(-11, 44, -10, 45) == []


def test_platforms():
    assert contains(PlatformMask(), JOHAN_SVERDRUP, OPEN_SEA) == [True, False]


def test_fish_farms():
    assert contains(FishFarmMask(), BJOROYA_SALMON, CHILE_SALMON, OPEN_SEA) == [True, True, False]
