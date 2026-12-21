"""A small synthetic Sentinel-1 IW SLC ``.SAFE``: two subswaths (IW1, IW2),
VV and VH each, three bursts of 300 lines, 1024 samples. An ascending,
right-looking scene off Lofoten; sea everywhere, one bright 'ship' in IW1 at
:data:`SHIP`, and a zero (no-data) strip at the head of every burst's first
samples. Real products are gigabytes; the tests build their own."""

from __future__ import annotations

import datetime
from pathlib import Path

import numpy
import rasterio
from pyproj import Transformer

from tests import orbit_fixture

NAME = "S1A_IW_SLC__1SDV_20260801T061010_20260801T061037_059999_07AAAA_1234.SAFE"
SWATHS = ("IW1", "IW2")
POLS = ("vv", "vh")

LINES_PER_BURST, BURSTS, WIDTH = 300, 3, 1024
#: lines each burst overlaps the next in time (about a ninth, as on a real IW swath): the
#: bursts are stacked without overlap in the image, so a line's azimuth time is not linear in it
OVERLAP = 30
LINE_TIME = 2.0556e-3  # seconds
HEIGHT = LINES_PER_BURST * BURSTS
RANGE_SPACING, AZIMUTH_SPACING = 2.3, 14.1
START = datetime.datetime(2026, 8, 1, 6, 10, 10)
STOP = datetime.datetime(2026, 8, 1, 6, 10, 37)
#: (row, col) of the bright target in IW1 (in the stacked image)
SHIP = (450, 512)
#: a second target, in the overlap of the first two bursts: the stacked image holds it twice, as imaged in burst 0
#: (line 285) and in burst 1 (line 15 of it, stacked line 315) at the same time
OVERLAP_SHIPS = ((285, 300), (LINES_PER_BURST + 15, 300))
SEA_POWER, SHIP_POWER = 32.0, 90_000.0  # DN squared

EPSG = 32633
X0, Y0 = 450_000.0, 7_600_000.0
#: metres per sample / line on the ground, the swath's own
DX_PER_COL, DY_PER_ROW = 4.0, 14.0
PLATFORM_HEADING = 348.0
LOOK = (PLATFORM_HEADING + 90.0) % 360  # right-looking
INCIDENCE_0, SLANT_RANGE_0 = 35.0, 850_000.0
ORBIT_OFFSET = 13.5  # seconds from the scene's start to its centre
NODE_ROWS, NODE_COLS = (0, 300, 600, 899), (0, 340, 680, 1023)
LIGHT_SPEED = 299_792_458.0
#: swath IW2 sits this many samples further out in range, so overlaps IW1's last ``WIDTH - IW2_COLS``, and its bursts
#: start this many line-times after IW1's
IW2_COLS, IW2_LINES = 900, 7
#: samples of invalid (zero) padding at IW1's far end and at IW2's near end, as on a real swath, where the padding is
#: over a thousand samples: the two share only the valid samples ``IW2_COLS + IW2_PAD`` to ``WIDTH - IW1_PAD``
IW1_PAD, IW2_PAD = 24, 60
#: what differs between swaths on a real product: IW2's own mid-swath incidence and azimuth pixel spacing
IW2_MID_INCIDENCE, IW2_AZIMUTH_SPACING = INCIDENCE_0 + 3.0, AZIMUTH_SPACING - 0.2
#: the merged image's seam: the middle of the valid overlap
SEAM = ((IW2_COLS + IW2_PAD) + (WIDTH - IW1_PAD) + 1) // 2
#: a ship in IW2 (stacked line, sample), and what IW2's first ``WIDTH - IW2_COLS`` samples -- the overlap with IW1 --
#: (after the padding) hold instead of sea, to see which swath a merged sample comes from
IW2_SHIP = (450, 600)
OVERLAP_POWER = 4 * SEA_POWER

_ALONG = numpy.array([numpy.sin(numpy.deg2rad(PLATFORM_HEADING)), numpy.cos(numpy.deg2rad(PLATFORM_HEADING))])
_ACROSS = numpy.array([numpy.sin(numpy.deg2rad(LOOK)), numpy.cos(numpy.deg2rad(LOOK))])


def line_time(row):
    """Line-times from the first burst's start at which image line ``row`` was
    imaged: its line within its burst, from the burst's start."""
    burst = min(int(row) // LINES_PER_BURST, BURSTS - 1)
    return burst * (LINES_PER_BURST - OVERLAP) + (row - burst * LINES_PER_BURST)


def utm(row, col, lines_late=0):
    """The UTM position of line ``row``, sample ``col`` of IW1 (or of a swath imaged ``lines_late`` line-times later):
    along the platform's heading with the line's azimuth time, along the look direction with the sample."""
    return tuple(
        numpy.array([X0, Y0]) + (line_time(row) + lines_late) * DY_PER_ROW * _ALONG + col * DX_PER_COL * _ACROSS
    )


#: the coalesced image: line ``k`` is at line-time ``k`` from the first burst's start
DEBURSTED_HEIGHT = (BURSTS - 1) * (LINES_PER_BURST - OVERLAP) + LINES_PER_BURST
SHIP_DEBURSTED = (int(line_time(SHIP[0])), SHIP[1])
#: the merged image: IW1's lines, IW2 ``IW2_LINES`` below them and ``IW2_COLS`` samples out
MERGED_HEIGHT = DEBURSTED_HEIGHT + IW2_LINES
MERGED_WIDTH = IW2_COLS + WIDTH
IW2_SHIP_MERGED = (int(line_time(IW2_SHIP[0])) + IW2_LINES, IW2_SHIP[1] + IW2_COLS)
OVERLAP_SHIP_DEBURSTED = (int(line_time(OVERLAP_SHIPS[0][0])), OVERLAP_SHIPS[0][1])

CENTRE_UTM = utm((HEIGHT - 1) / 2, (WIDTH - 1) / 2)
TARGET = tuple(reversed(Transformer.from_crs(EPSG, 4326, always_xy=True).transform(*CENTRE_UTM)))


def _time(offset: float) -> str:
    return (START + datetime.timedelta(seconds=offset)).strftime("%Y-%m-%dT%H:%M:%S.%f")


def _manifest() -> str:
    to_latlon = Transformer.from_crs(EPSG, 4326, always_xy=True)
    corners = [utm(0, 0), utm(0, WIDTH), utm(HEIGHT, WIDTH), utm(HEIGHT, 0)]
    coords = " ".join(f"{lat:.6f},{lon:.6f}" for lon, lat in (to_latlon.transform(x, y) for x, y in corners))
    return f"""<?xml version="1.0"?>
<xfdu:XFDU xmlns:xfdu="urn:ccsds:schema:xfdu:1" xmlns:safe="http://www.esa.int/safe/sentinel-1.0" xmlns:gml="http://www.opengis.net/gml">
<metadataSection><metadataObject ID="acquisitionPeriod"><metadataWrap><xmlData>
<safe:acquisitionPeriod><safe:startTime>{START.strftime('%Y-%m-%dT%H:%M:%S.%f')}</safe:startTime><safe:stopTime>{STOP.strftime('%Y-%m-%dT%H:%M:%S.%f')}</safe:stopTime></safe:acquisitionPeriod>
</xmlData></metadataWrap></metadataObject>
<metadataObject ID="measurementFrameSet"><metadataWrap><xmlData><safe:frameSet><safe:frame><safe:footPrint srsName="http://www.opengis.net/gml/srs/epsg.xml#4326"><gml:coordinates>{coords}</gml:coordinates></safe:footPrint></safe:frame></safe:frameSet></xmlData></metadataWrap></metadataObject>
</metadataSection></xfdu:XFDU>
"""


def _annotation(col_offset: int, lines_late: int, valid: tuple[int, int], mid_incidence: float, azimuth_spacing: float) -> str:
    to_latlon = Transformer.from_crs(EPSG, 4326, always_xy=True)
    heights = (0.0,)
    inc = numpy.deg2rad(INCIDENCE_0)
    points = []
    for row in NODE_ROWS:
        for col in NODE_COLS:
            lon, lat = to_latlon.transform(*utm(row, col + col_offset, lines_late))
            slant_time = 2 * (SLANT_RANGE_0 + RANGE_SPACING * (col + col_offset)) / LIGHT_SPEED
            points.append(
                f"<geolocationGridPoint><azimuthTime>{_time((line_time(row) + lines_late) * LINE_TIME)}</azimuthTime><slantRangeTime>{slant_time}</slantRangeTime>"
                f"<line>{row}</line><pixel>{col}</pixel><latitude>{lat}</latitude><longitude>{lon}</longitude>"
                f"<height>{heights[0]}</height><incidenceAngle>{INCIDENCE_0 + 0.01 * col}</incidenceAngle>"
                f"<elevationAngle>{INCIDENCE_0 - 3 + 0.01 * col}</elevationAngle></geolocationGridPoint>"
            )
    times, positions, velocities = orbit_fixture.states(
        *TARGET, look_bearing=LOOK, incidence=INCIDENCE_0, slant_range=SLANT_RANGE_0,
        right_looking=True, times=numpy.arange(-20.0, 61.0, 10.0) - ORBIT_OFFSET,
    )
    orbits = "".join(
        f"<orbit><time>{_time(ORBIT_OFFSET + t)}</time>"
        f"<position><x>{p[0]}</x><y>{p[1]}</y><z>{p[2]}</z></position>"
        f"<velocity><x>{v[0]}</x><y>{v[1]}</y><z>{v[2]}</z></velocity></orbit>"
        for t, p, v in zip(times, positions, velocities)
    )
    bursts = "".join(
        f"<burst><azimuthTime>{_time((b * (LINES_PER_BURST - OVERLAP) + lines_late) * LINE_TIME)}</azimuthTime>"
        f"<firstValidSample count=\"{LINES_PER_BURST}\">{(" ".join([str(valid[0])] * LINES_PER_BURST))}</firstValidSample>"
        f"<lastValidSample count=\"{LINES_PER_BURST}\">{(" ".join([str(valid[1])] * LINES_PER_BURST))}</lastValidSample></burst>"
        for b in range(BURSTS)
    )
    return f"""<?xml version="1.0"?>
<product>
<generalAnnotation><productInformation><pass>Ascending</pass><platformHeading>{PLATFORM_HEADING - 360}</platformHeading></productInformation>
<orbitList count="{len(times)}">{orbits}</orbitList></generalAnnotation>
<imageAnnotation><imageInformation><incidenceAngleMidSwath>{mid_incidence}</incidenceAngleMidSwath>
<slantRangeTime>{2 * (SLANT_RANGE_0 + RANGE_SPACING * col_offset) / LIGHT_SPEED}</slantRangeTime><azimuthTimeInterval>{LINE_TIME}</azimuthTimeInterval><azimuthPixelSpacing>{azimuth_spacing}</azimuthPixelSpacing><rangePixelSpacing>{RANGE_SPACING}</rangePixelSpacing>
<numberOfSamples>{WIDTH}</numberOfSamples><numberOfLines>{HEIGHT}</numberOfLines></imageInformation></imageAnnotation>
<swathTiming><linesPerBurst>{LINES_PER_BURST}</linesPerBurst><samplesPerBurst>{WIDTH}</samplesPerBurst><burstList count="{BURSTS}">{bursts}</burstList></swathTiming>
<geolocationGrid><geolocationGridPointList count="{len(points)}">{''.join(points)}</geolocationGridPointList></geolocationGrid>
</product>
"""


def _image(swath: str, pol: str) -> numpy.ndarray:
    power = numpy.full((HEIGHT, WIDTH), SEA_POWER if pol == "vv" else SEA_POWER / 16)
    ships = (SHIP, *OVERLAP_SHIPS) if swath == "IW1" else (IW2_SHIP,)
    for row, col in ships:
        power[row - 1: row + 2, col - 1: col + 2] = SHIP_POWER if pol == "vv" else SHIP_POWER / 10
    if swath == "IW1":
        power[:, WIDTH - IW1_PAD:] = 0.0
    else:
        power[:, IW2_PAD: WIDTH - IW2_COLS] = OVERLAP_POWER
        power[:, :IW2_PAD] = 0.0
    for burst in range(BURSTS):
        power[burst * LINES_PER_BURST, :] = 0.0  # a burst's first line is not valid
    amplitude = numpy.sqrt(power / 2)
    return (amplitude + 1j * amplitude).astype("complex64")


def build(root) -> Path:
    """Write the SAFE under ``root`` and return its path."""
    safe = Path(root) / NAME
    (safe / "measurement").mkdir(parents=True)
    (safe / "annotation").mkdir()
    (safe / "preview").mkdir()
    (safe / "manifest.safe").write_text(_manifest())
    for number, swath in enumerate(SWATHS):
        for index, pol in enumerate(POLS):
            stem = f"s1a-{swath.lower()}-slc-{pol}-20260801t061010-20260801t061037-059999-07aaaa-{number * 2 + index + 1:03d}"
            (safe / "annotation" / f"{stem}.xml").write_text(_annotation(*(
                (IW2_COLS, IW2_LINES, (IW2_PAD, WIDTH - 1), IW2_MID_INCIDENCE, IW2_AZIMUTH_SPACING)
                if swath == "IW2"
                else (0, 0, (0, WIDTH - IW1_PAD - 1), INCIDENCE_0, AZIMUTH_SPACING)
            )))
            with rasterio.open(
                safe / "measurement" / f"{stem}.tiff", "w", driver="GTiff", height=HEIGHT, width=WIDTH,
                count=1, dtype="complex_int16",
            ) as dst:
                dst.write(_image(swath, pol)[numpy.newaxis])
    from PIL import Image

    Image.new("RGB", (64, 64), (10, 20, 30)).save(safe / "preview" / "quick-look.png")
    return safe
