"""A small synthetic NISAR L1 RSLC ``.h5``, laid out per the RSLC product
specification (JPL D-102268) -- real granules are several GB and need an
Earthdata login, so the tests build their own.

A descending, left-looking frame off Lofoten in radar geometry, dual-pol
(HH / HV): sea everywhere, one bright 'ship' at :data:`SHIP`, and a zero
(no-data) strip down the left edge. Its geolocation cube maps a sample
linearly onto a UTM 33N grid, so a pixel's place is known exactly.
"""

from __future__ import annotations

import numpy
from pyproj import Transformer

from tests import orbit_fixture

NAME = "NISAR_L1_PR_RSLC_008_029_D_010_4005_DHDH_A_20260801T061010_20260801T061025_P05023_F_F_J_001.h5"

HEIGHT, WIDTH = 900, 1100
#: seconds between lines, metres between range samples
TIME_STEP = 0.001
RANGE_STEP = 5.0
RANGE_0 = 880_000.0
EPSG = 32633
#: the cube's UTM position of line 0, sample 0, and its metres per line / sample
X0, Y0 = 450_000.0, 7_600_000.0
DX_PER_COL = 8.7
DY_PER_ROW = 6.9
#: (row, col) of the bright target
SHIP = (450, 550)
SEA_POWER = 10 ** (-25 / 10)
SHIP_POWER = 10 ** (10 / 10)

PLATFORM_HEADING = 192.0  # descending
LOOK = (PLATFORM_HEADING - 90.0) % 360  # left-looking
INCIDENCE_0 = 35.0
SLANT_RANGE_0 = 900_000.0
CUBE_HEIGHTS = (-500.0, 500.0, 1500.0)
#: cube nodes, in lines / samples from the swath's own origin
CUBE_ROWS = numpy.arange(-50, 951, 100)
CUBE_COLS = numpy.arange(-50, 1151, 100)
#: the grid's middle, which the synthetic orbit images broadside at the
#: granule's timestamp -- 27.75 s into its orbit times
_ALONG = numpy.array([numpy.sin(numpy.deg2rad(PLATFORM_HEADING)), numpy.cos(numpy.deg2rad(PLATFORM_HEADING))])
_ACROSS = numpy.array([numpy.sin(numpy.deg2rad(LOOK)), numpy.cos(numpy.deg2rad(LOOK))])


def utm(row, col):
    """The UTM position of line ``row``, sample ``col``: rows run along the
    platform's heading, samples along the look direction (left of it)."""
    row, col = numpy.asarray(row, dtype=float), numpy.asarray(col, dtype=float)
    return (
        X0 + row * DY_PER_ROW * _ALONG[0] + col * DX_PER_COL * _ACROSS[0],
        Y0 + row * DY_PER_ROW * _ALONG[1] + col * DX_PER_COL * _ACROSS[1],
    )


TARGET = tuple(reversed(Transformer.from_crs(EPSG, 4326, always_xy=True).transform(
    *utm((HEIGHT - 1) / 2, (WIDTH - 1) / 2)
)))
ORBIT_OFFSET = 27.75
#: the swath's outline (lon / lat), from the grid's corners
_CORNERS = [
    Transformer.from_crs(EPSG, 4326, always_xy=True).transform(*utm(r, c))
    for r, c in ((0, 0), (0, WIDTH - 1), (HEIGHT - 1, WIDTH - 1), (HEIGHT - 1, 0))
]
BOUNDS = (
    min(lon for lon, _ in _CORNERS), min(lat for _, lat in _CORNERS),
    max(lon for lon, _ in _CORNERS), max(lat for _, lat in _CORNERS),
)


def _s(text: str):
    return numpy.bytes_(text)


def _complex(power: numpy.ndarray) -> numpy.ndarray:
    """``power`` as the compound ``{r, i}`` complex dtype NISAR writes, every
    sample at a phase of 45 degrees."""
    amplitude = numpy.sqrt(numpy.nan_to_num(power)) / numpy.sqrt(2)
    out = numpy.zeros(power.shape, dtype=[("r", "<f4"), ("i", "<f4")])
    out["r"], out["i"] = amplitude, amplitude
    return out


def build(path, frequency: str = "frequencyA") -> None:
    import h5py

    hh = numpy.full((HEIGHT, WIDTH), SEA_POWER, dtype="float32")
    hh[SHIP[0] - 2: SHIP[0] + 3, SHIP[1] - 1: SHIP[1] + 2] = SHIP_POWER
    hh[:, :10] = 0.0
    hv = hh / 10

    with h5py.File(path, "w") as f:
        ident = f.create_group("/science/LSAR/identification")
        for key, value in {
            "zeroDopplerStartTime": "2026-08-01T06:10:10.000000000",
            "zeroDopplerEndTime": "2026-08-01T06:10:25.500000000",
            "granuleId": NAME[:-3],
            "lookDirection": "Left",
            "orbitPassDirection": "Descending",
            "boundingPolygon": "POLYGON Z (("
            + ", ".join(f"{lon} {lat} 0" for lon, lat in [*_CORNERS, _CORNERS[0]]) + "))",
        }.items():
            ident[key] = _s(value)
        ident["absoluteOrbitNumber"] = numpy.uint32(5023)
        ident["trackNumber"] = numpy.uint8(29)
        ident["frameNumber"] = numpy.uint16(10)

        swaths = f.create_group("/science/LSAR/RSLC/swaths")
        swaths["zeroDopplerTime"] = 7.0 + TIME_STEP * numpy.arange(HEIGHT)
        swaths["zeroDopplerTime"].attrs["units"] = _s("seconds since 2026-08-01T06:10:10")
        swaths["zeroDopplerTimeSpacing"] = TIME_STEP
        grid = swaths.create_group(frequency)
        grid["slantRange"] = RANGE_0 + RANGE_STEP * numpy.arange(WIDTH)
        grid["slantRangeSpacing"] = RANGE_STEP
        grid["listOfPolarizations"] = numpy.array([b"HH", b"HV"])
        for pol, power in (("HH", hh), ("HV", hv)):
            grid.create_dataset(pol, data=_complex(power), chunks=(128, 128), compression="gzip")

        geo = f.create_group("/science/LSAR/RSLC/metadata/geolocationGrid")
        geo["zeroDopplerTime"] = 7.0 + TIME_STEP * CUBE_ROWS
        geo["zeroDopplerTime"].attrs["units"] = _s("seconds since 2026-08-01T06:10:10")
        geo["slantRange"] = RANGE_0 + RANGE_STEP * CUBE_COLS
        heights = numpy.array(CUBE_HEIGHTS)
        geo["heightAboveEllipsoid"] = heights
        geo["epsg"] = numpy.uint32(EPSG)
        shape = (len(heights), len(CUBE_ROWS), len(CUBE_COLS))
        # values move linearly with height, so only an interpolation to sea
        # level -- halfway between the -500 m and 500 m layers -- gives the base value
        per_metre = heights[:, None, None] * numpy.ones(shape)
        x, y = utm(CUBE_ROWS[None, :, None], CUBE_COLS[None, None, :])
        geo["coordinateX"] = x + 0.1 * per_metre
        geo["coordinateY"] = y + 0.0 * per_metre
        inc = INCIDENCE_0 - 0.001 * per_metre
        geo["incidenceAngle"] = inc.astype("float32")
        geo["elevationAngle"] = (inc - 3).astype("float32")
        geo["losUnitVectorX"] = (-numpy.sin(numpy.deg2rad(LOOK)) * numpy.sin(numpy.deg2rad(inc))).astype("float32")
        geo["losUnitVectorY"] = (-numpy.cos(numpy.deg2rad(LOOK)) * numpy.sin(numpy.deg2rad(inc))).astype("float32")
        geo["alongTrackUnitVectorX"] = numpy.full(shape, numpy.sin(numpy.deg2rad(PLATFORM_HEADING)), "float32")
        geo["alongTrackUnitVectorY"] = numpy.full(shape, numpy.cos(numpy.deg2rad(PLATFORM_HEADING)), "float32")
        geo["groundTrackVelocity"] = numpy.full(shape[1:], 6_900.0)

        orbit = f.create_group("/science/LSAR/RSLC/metadata/orbit")
        times = numpy.arange(0.0, 60.0, 10.0)
        orbit["time"] = times
        orbit["time"].attrs["units"] = _s("seconds since 2026-08-01T06:09:50")
        _, positions, velocities = orbit_fixture.states(
            *TARGET, look_bearing=LOOK, incidence=INCIDENCE_0, slant_range=SLANT_RANGE_0,
            right_looking=False, times=times - ORBIT_OFFSET,
        )
        orbit["velocity"] = velocities
        orbit["position"] = positions
