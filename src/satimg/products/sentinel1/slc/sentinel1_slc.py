"""Sentinel-1 SLC (IW and EW) reader."""

from __future__ import annotations

import re
import warnings
from functools import cached_property

import numpy
import PIL.Image
import xarray

from satimg.metadata.metadata import Metadata
from satimg.products.sentinel1.slc import sentinel1_slc_parsing as parsing
from satimg.readers.deburst import deburst as coalesce
from satimg.readers.deburst import height as coalesced_height
from satimg.readers.deswath import SwathsDoNotMerge
from satimg.readers.deswath import deswath as merge_swaths
from satimg.readers.deswath import layout as swath_layout
from satimg.readers.deswath import size as merged_size
from satimg.readers.deswath import strips as swath_strips
from satimg.readers.raster import keep_open, merge_bands
from satimg.readers.thumbnail import load_thumbnail
from satimg.registry import register
from satimg.sar_orbit_geometry import SAROrbitGeometry
from satimg.sar_product import SARProduct
from satimg.source.source import Source
from satimg.tiling import as_band_yx, label_bands


@register(r"^S1[ABCD]_(IW|EW)_SLC__1S[SD][HV]_\d{8}T\d{6}_\d{8}T\d{6}.*\.SAFE$")
class Sentinel1SLC(SARProduct):
    """Single-look-complex Sentinel-1, either acquisition mode: by default all of its subswaths as one image.

    A SLC is three (IW) or five (EW) subswaths, each its own image in its own slant-range geometry. By default
    (``deswath=None``) the reader merges them, deburst, into one continuous image (:attr:`swath` is
    ``"IW1+IW2+IW3"``): each is placed by its own first line (azimuth time) and first sample (slant-range time),
    rounded to the nearest, so nothing is resampled, and in the range overlap of two the seam is the middle of the samples that hold data in both (each swath is padded with zeros at its ends, so that is far less than the whole overlap).
    Lazy, like the deburst; what no swath covers is zero; the phases of different swaths are not aligned.
    ``swath=`` picks one subswath instead (:attr:`swaths` lists them), as does ``deswath=False`` (the first,
    ``IW1`` or ``EW1``). If a product's swaths cannot share a grid (different line times or polarisations) the
    default warns and opens the first alone, so a product is never unreadable for it; ``deswath=True`` raises
    :class:`~satimg.readers.deswath.SwathsDoNotMerge`::

        source = satimg.source.source_factory.open_source(path)
        product = Sentinel1SLC(source, swath="IW2")

    ``raw`` holds the swath's complex image, one ``complex64`` band per
    polarisation (``VV``, ``VH``, ...), in the swath's slant-range geometry:
    azimuth down the image, slant range across it. A swath is stacked from
    bursts (:attr:`metadata` ``attrs["lines_per_burst"]``, ``["burst_count"]``)
    that overlap each other in time by a tenth or so (a couple of kilometres), and whose edge lines and samples
    are zero. The product ships them stacked, the overlap kept, so a ship in it is in the image twice, a line is
    not at a fixed azimuth spacing from the next across a seam, and a box drawn on one copy is not on the other.
    By default (``deburst=True``) the reader coalesces them, lazily, into one continuous image: line ``k`` is the
    ground imaged ``k`` line-times (``attrs["azimuth_time_interval"]`` seconds) after the first burst started,
    taken from the burst whose middle is nearest in time, at its nearest line. Nothing is resampled -- a line is at
    most half a line-time (7 m) from its true time -- and the phase is not deramped, so the image is for amplitude
    and power; each target is in it once, the transformer is a plain grid (a line is a time), and the burst edges'
    zeros are gone but for the first line. ``deburst=False`` gives the stacked image, with a
    :class:`~satimg.transform.burst_transformer.BurstTransformer` placing a point in the burst nearest its middle.
    ``visual`` is the usual dB -> sigmoid stretch of the mean power as a single
    greyscale band.

    ``metadata`` carries the swath's ``geolocationGridPoint`` fields
    (``incidence_angle``, ``elevation_angle``, ``slant_range_time``, ``height``)
    and its ``attrs`` the annotation's orbit state vectors (``orbit``), which
    the moving-target correction and heading conversions
    (:class:`~satimg.sar_product.SARProduct`) work from. ``transformer``
    places a target on the sea surface (the geoid), as a ship is;
    ``terrain_transformer`` is the grid at its own heights. :attr:`footprint`
    is the whole product's, not the swath's.
    """

    @classmethod
    def scene_key(cls, name: str) -> str | None:
        return parsing.scene_key(name)

    def __init__(self, source: Source, swath: str | None = None, deburst: bool = True, deswath: bool | None = None):
        super().__init__(source)
        if deswath is not None:
            return self._setup(swath, deburst, deswath)
        if swath is not None or not deburst:  # one swath was asked for, or the stacked image
            return self._setup(swath, deburst, False)
        try:  # the default: merge, unless the swaths cannot share a grid -- then the first, as the product ships it
            self._setup(None, deburst, True)
        except SwathsDoNotMerge as e:
            warnings.warn(f"{self._source.name}: the swaths are not merged ({e}); this is {next(iter(parsing.swath_files(self._source)))} alone", stacklevel=2)
            self._setup(None, deburst, False)

    def _setup(self, swath: str | None, deburst: bool, deswath: bool) -> None:
        self._deburst, self._deswath = deburst, deswath
        self._files = parsing.swath_files(self._source)
        if deswath:
            if swath is not None:
                raise ValueError("deswath=True merges every swath; it takes no swath=")
            if not deburst:
                raise ValueError("deswath=True merges deburst swaths; it needs deburst=True")
            swaths = list(self._files)
        else:
            swath = next(iter(self._files)) if swath is None else swath.upper()
            if swath not in self._files:
                raise ValueError(f"no swath {swath!r}; the product has {list(self._files)}")
            swaths = [swath]
        self._swath = "+".join(swaths)
        meta = parsing.read_manifest(self._source)
        self._timestamp = meta["timestamp"]
        self._footprint = meta["footprint"]
        read = [self._read_swath(name) for name in swaths]
        points, attrs, shape = read[0][0]
        attrs |= {"swath": self._swath, "polarisations": [p.upper() for p in self._files[swaths[0]]]}
        timing = read[0][1]
        attrs |= {
            "lines_per_burst": timing["lines"],
            "burst_count": len(timing["burst_times"]),
            "azimuth_time_interval": timing["interval"],
        }
        self._points, self._timing = points, timing
        if deswath:
            self._init_deswath(swaths, read, attrs)
            return
        if deburst:
            starts = parsing.burst_starts(timing)
            shape = (coalesced_height(starts, timing["lines"]), shape[1])
            fields = parsing.build_fields(parsing.line_time_points(points, timing))
        else:
            fields = parsing.build_fields(points)
        attrs |= {"deburst": deburst, "deswath": False}
        self._geometry = SAROrbitGeometry(
            parsing.build_sea_level_transformer(points, attrs["range_pixel_spacing"], timing, deburst), fields, attrs, shape
        )

    def _read_swath(self, swath: str):
        annotation = next(iter(self._files[swath].values()))["annotation"]
        geolocation = parsing.read_geolocation(self._source, annotation, self._timestamp)
        return geolocation, parsing.read_timing(self._source, annotation)

    def _init_deswath(self, swaths: list[str], read, attrs: dict) -> None:
        """The geometry of the swaths merged: each one deburst, then placed by its own first line and first sample."""
        pols = {name: list(self._files[name]) for name in swaths}
        if any(p != pols[swaths[0]] for p in pols.values()):
            raise SwathsDoNotMerge(f"the swaths do not share their polarisations: {pols}")
        timings = [timing for _, timing in read]
        if any(abs(t["interval"] - timings[0]["interval"]) > 1e-9 * timings[0]["interval"] for t in timings):
            raise SwathsDoNotMerge("the swaths' line times differ; they cannot share a grid")
        spacing = attrs["range_pixel_spacing"]
        starts = [parsing.burst_starts(t) for t in timings]
        heights = [coalesced_height(st, t["lines"]) for st, t in zip(starts, timings, strict=True)]
        widths = [geolocation[2][1] for geolocation, _ in read]
        rows, cols = swath_layout(
            [t["burst_times"][0] for t in timings], [t["slant_range_time"] for t in timings], timings[0]["interval"], spacing
        )
        valid = [t["valid"] or (0, w) for t, w in zip(timings, widths, strict=True)]
        seams = swath_strips(cols, widths, valid)
        self._valid = valid
        self._layout = (rows, cols)
        self._swath_names = swaths
        self._swath_starts = starts
        self._swath_timings = timings
        self._mosaic_points = parsing.mosaic_points([g[0] for g, _ in read], timings, rows, cols, seams)
        fields = parsing.mosaic_fields(
            [parsing.build_fields(parsing.line_time_points(g[0], t)) for g, t in zip((g for g, _ in read), timings, strict=True)],
            rows, cols, seams,
        )
        attrs |= {
            "deburst": True,
            "deswath": True,
            "swaths": swaths,
            "lines_per_burst": [t["lines"] for t in timings],
            "burst_count": [len(t["burst_times"]) for t in timings],
        }
        self._geometry = SAROrbitGeometry(
            parsing.build_mosaic_sea_level_transformer(self._mosaic_points, spacing),
            fields, attrs, merged_size(rows, cols, heights, widths),
        )

    @property
    def swath(self) -> str:
        """The subswath this product is: ``IW1``, ``EW3``, ..."""
        return self._swath

    @property
    def swaths(self) -> list[str]:
        """The subswaths the product holds, for ``swath=``."""
        return list(self._files)

    @cached_property
    def terrain_transformer(self):
        """The geolocation grid as the product ships it: each point's latitude / longitude at the grid's own ``height``
        (a DEM's, about 0 m over the sea). :attr:`transformer`, the default, is the same grid for a target on the sea
        surface, where a ship is; this one is for a target at the grid's height (a point on the terrain it describes)."""
        if self._deswath:
            return parsing.build_mosaic_transformer(self._mosaic_points)
        return parsing.build_transformer(self._points, self._timing, self._deburst)

    @property
    def mode(self) -> str:
        m = re.search(r"_(IW|EW)_", self._source.name)
        return m.group(1) if m else "IW"

    def _measurements(self, swath: str) -> dict[str, str]:
        """``swath``'s measurement rasters' paths to their polarisations, in band order."""
        return {self._source.raster_path(files["measurement"]): pol for pol, files in self._files[swath].items()}

    def _open_swath(self, swath: str, starts, timing, tile: int | tuple[int, int], overview: int):
        """``swath``'s image as the product reads it -- stacked, or deburst -- and the raster it keeps open."""
        measurements = self._measurements(swath)
        merged = merge_bands(list(measurements), tile=tile, overview=overview)
        stacked = label_bands(as_band_yx(merged), [pol.upper() for pol in measurements.values()])
        if not self._deburst:
            return stacked, merged
        tw, th = (tile, tile) if isinstance(tile, int) else tile
        return coalesce(stacked, starts, timing["lines"]).chunk({"band": -1, "x": tw, "y": th}), merged

    def _open_raw(self, tile: int | tuple[int, int], overview: int = 1) -> xarray.DataArray:
        if not self._deswath:
            da, merged = self._open_swath(self._swath, parsing.burst_starts(self._timing), self._timing, tile, overview)
            return keep_open(da, merged)
        opened = [
            self._open_swath(name, starts, timing, tile, overview)
            for name, starts, timing in zip(self._swath_names, self._swath_starts, self._swath_timings, strict=True)
        ]
        tw, th = (tile, tile) if isinstance(tile, int) else tile
        da = merge_swaths([im for im, _ in opened], *self._layout, self._valid).chunk({"band": -1, "x": tw, "y": th})
        da.set_close(lambda: [merged.close() for _, merged in opened])
        return da

    def _render_visual(
        self, raw: xarray.DataArray, tile: int | tuple[int, int]
    ) -> xarray.DataArray:
        power = abs(raw) ** 2
        # the zero samples of a burst's edges stay black, not the dB of nothing
        db = (10 * numpy.log10(power.where(power > 0))).mean("band")
        u8 = (255 / (1 + numpy.exp(-((db - 20) * 0.18)))).fillna(0).clip(0, 255).astype("uint8")
        return label_bands(as_band_yx(u8), ("amplitude",))

    def _read_metadata(self) -> Metadata:
        return self._geometry.metadata

    def thumbnail(self) -> PIL.Image.Image:
        """The shipped preview PNG, forced to greyscale (see
        :meth:`~satimg.products.sentinel1.grd.sentinel1_grd.Sentinel1GRD.thumbnail`)."""
        for name in ("thumbnail.png", "quick-look.png"):
            relpath = f"preview/{name}"
            if self._source.exists(relpath):
                return load_thumbnail(self._source, relpath, greyscale=True)
        raise FileNotFoundError(f"no preview image under {self._source.name}")
