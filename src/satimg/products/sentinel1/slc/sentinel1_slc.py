"""Sentinel-1 SLC (IW and EW) reader."""

from __future__ import annotations

import re
from functools import cached_property

import numpy
import PIL.Image
import xarray

from satimg.metadata.metadata import Metadata
from satimg.products.sentinel1.slc import sentinel1_slc_parsing as parsing
from satimg.readers.deburst import deburst as coalesce
from satimg.readers.deburst import height as coalesced_height
from satimg.readers.deswath import deswath as merge_swaths
from satimg.readers.deswath import layout as swath_layout
from satimg.readers.deswath import size as merged_size
from satimg.readers.deswath import stack as stack_swaths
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
    """Single-look-complex Sentinel-1, either acquisition mode: the whole product, every subswath and every burst, as one
    image to read across.

    A SLC is three (IW) or five (EW) subswaths, each its own image in its own slant-range geometry and each stacked from
    bursts that overlap in time by a tenth or so. ``merge`` says whether the reader undoes that, lazily and without
    resampling a sample:

    * ``merge=True`` (the default) is the whole product as one continuous image, each target once. Each swath's bursts are
      coalesced (*deburst*): line ``k`` is the ground imaged ``k`` line-times (``attrs["azimuth_time_interval"]`` seconds)
      after the swath's first burst started, taken from the burst whose middle is nearest in time, at its nearest line --
      at most half a line-time (7 m) from its true time -- and the transformer is a plain grid. Then the swaths are
      merged (*de-swath*): each is placed by its own first line (azimuth time) and first sample (slant-range time),
      rounded to the nearest, and in the range overlap of two the seam is the middle of the samples that hold data in
      both -- each swath is zero-padded at its ends, over a thousand samples at the near end on IW, so that is far less
      than the whole overlap. What no swath covers is zero.
    * ``merge=False`` is the product as shipped: every swath one after another down the image, in order (:attr:`swaths`),
      the narrower padded with zeros on the right, each stacked from its bursts with the overlap kept, so a ship in an
      overlap is in the image twice. A :class:`~satimg.transform.stack_transformer.StackTransformer` places a point in the
      swath it is most central in, and a :class:`~satimg.transform.burst_transformer.BurstTransformer` in the burst
      nearest its middle.

    ``raw`` holds one ``complex64`` band per polarisation (``VV``, ``VH``, ...), azimuth down the image, slant range
    across it; the phase is not deramped, nor aligned between swaths, so the merged image is for amplitude and power.
    ``visual`` is the usual dB -> sigmoid stretch of the mean power as a single greyscale band.

    ``metadata`` carries the ``geolocationGridPoint`` fields (``incidence_angle``, ``elevation_angle``,
    ``slant_range_time``, ``height``), each swath's own where it is, and its ``attrs`` the annotation's orbit state
    vectors (``orbit``), which the moving-target correction and heading conversions
    (:class:`~satimg.sar_product.SARProduct`) work from. ``attrs["swaths"]`` lists the swaths, ``["first_line_time"]`` is the
    image's first line (a line's time is that plus its row times ``azimuth_time_interval``, once deburst), and the scalars
    (``incidence_angle_mid_swath``, the pixel spacings) are those of the swath in the middle of the image.
    ``attrs["by_swath"]`` keeps each swath's own: those, its bursts (``lines_per_burst``, ``burst_count``,
    ``burst_times``), ``first_line_time``, ``slant_range_time`` of its first sample, ``valid_samples``, where it starts in
    the image (``row``, ``col``) and its ``height`` and ``width`` there, and, merged, the samples it ``supplies``.
    ``transformer`` places a target on the sea surface (the geoid), as a ship is; ``terrain_transformer`` is the grid at its
    own heights. :attr:`footprint` is the whole product's.
    """

    @classmethod
    def scene_key(cls, name: str) -> str | None:
        return parsing.scene_key(name)

    def __init__(self, source: Source, merge: bool = True):
        super().__init__(source)
        deburst = deswath = merge
        self._deburst = self._deswath = merge
        self._files = parsing.swath_files(self._source)
        self._swath_names = list(self._files)
        self._swath = "+".join(self._swath_names)
        meta = parsing.read_manifest(self._source)
        self._timestamp = meta["timestamp"]
        self._footprint = meta["footprint"]
        read = [self._read_swath(name) for name in self._swath_names]
        self._points = [geolocation[0] for geolocation, _ in read]
        self._swath_timings = [timing for _, timing in read]
        self._swath_starts = [parsing.burst_starts(t) for t in self._swath_timings]
        self._spacings = [geolocation[1]["range_pixel_spacing"] for geolocation, _ in read]
        if deburst:
            heights = [coalesced_height(st, t["lines"]) for st, t in zip(self._swath_starts, self._swath_timings, strict=True)]
        else:
            heights = [geolocation[2][0] for geolocation, _ in read]
        widths = [geolocation[2][1] for geolocation, _ in read]
        if deburst:
            grids = [
                parsing.line_time_fields(points, timing)
                for points, timing in zip(self._points, self._swath_timings, strict=True)
            ]
        else:
            grids = [parsing.build_fields(points) for points in self._points]
        if deswath:
            rows, cols = swath_layout(
                [t["burst_times"][0] for t in self._swath_timings],
                [t["slant_range_time"] for t in self._swath_timings],
                self._swath_timings[0]["interval"],
                self._spacings[0],
            )
            self._valid = [t["valid"] for t in self._swath_timings]
            seams = swath_strips(cols, widths, self._valid)
            self._layout = (rows, cols)
            self._mosaic_points = parsing.mosaic_points(self._points, self._swath_timings, rows, cols, seams)
            fields = parsing.mosaic_fields(grids, rows, cols, seams)
            transformer = parsing.build_mosaic_sea_level_transformer(self._mosaic_points, self._spacings[0])
            shape = merged_size(rows, cols, heights, widths)
            middle = shape[1] // 2
            mid = next(i for i, (first, stop) in enumerate(seams) if first <= middle < stop)
        else:
            rows = [int(r) for r in numpy.cumsum([0, *heights[:-1]])]
            cols, seams = [0] * len(heights), None
            self._stack = (rows, heights, widths)
            fields = parsing.stack_fields(grids, rows, heights, widths)
            transformer = parsing.build_stack_transformer(
                [
                    parsing.build_sea_level_transformer(points, spacing, timing, deburst)
                    for points, spacing, timing in zip(self._points, self._spacings, self._swath_timings, strict=True)
                ],
                rows, heights, widths,
            )
            shape = (sum(heights), max(widths))
            mid = next(i for i, (row, h) in enumerate(zip(rows, heights, strict=True)) if row <= shape[0] // 2 < row + h)
        # what describes one swath -- the mid-swath incidence, the pixel spacings, the bursts -- is kept per swath, with
        # where the swath sits in the image; the scalars are those of the swath in the middle of it
        attrs = dict(read[mid][0][1])
        attrs |= {
            "swath": self._swath,
            "swaths": self._swath_names,
            "polarisations": [p.upper() for p in self._files[self._swath_names[mid]]],
            "azimuth_time_interval": self._swath_timings[mid]["interval"],
            "deburst": deburst,
            "deswath": deswath,
            "first_line_time": min(t["burst_times"][0] for t in self._swath_timings).isoformat(),
            "by_swath": {
                name: self._swath_attrs(read[i], rows[i], cols[i], seams[i] if seams else None, heights[i], widths[i])
                for i, name in enumerate(self._swath_names)
            },
        }
        self._geometry = SAROrbitGeometry(transformer, fields, attrs, shape)

    def _read_swath(self, swath: str):
        annotation = next(iter(self._files[swath].values()))["annotation"]
        geolocation = parsing.read_geolocation(self._source, annotation, self._timestamp)
        return geolocation, parsing.read_timing(self._source, annotation)

    @staticmethod
    def _swath_attrs(read, row: int, col: int, supplies: tuple[int, int] | None, height: int, width: int) -> dict:
        """One swath's own metadata, and where it sits in the image: its first ``row`` and ``col``, its ``height`` and
        ``width`` there and, merged, the samples it ``supplies``."""
        (_, geo_attrs, _), timing = read
        out = {
            **{k: v for k, v in geo_attrs.items() if k not in ("orbit", "pass", "platform_heading")},
            "azimuth_time_interval": timing["interval"],
            "lines_per_burst": timing["lines"],
            "burst_count": len(timing["burst_times"]),
            "burst_times": [t.isoformat() for t in timing["burst_times"]],
            "first_line_time": timing["burst_times"][0].isoformat(),
            "slant_range_time": timing["slant_range_time"],
            "valid_samples": list(timing["valid"]),
            "row": row, "col": col, "height": height, "width": width,
        }
        if supplies is not None:
            out["supplies"] = list(supplies)
        return out

    @property
    def swath(self) -> str:
        """Every subswath the product holds, joined: ``"IW1+IW2+IW3"``."""
        return self._swath

    @property
    def swaths(self) -> list[str]:
        """The subswaths the product holds, in the order they are in the image."""
        return list(self._swath_names)

    @cached_property
    def terrain_transformer(self):
        """The geolocation grid as the product ships it: each point's latitude / longitude at the grid's own ``height``
        (a DEM's, about 0 m over the sea). :attr:`transformer`, the default, is the same grid for a target on the sea
        surface, where a ship is; this one is for a target at the grid's height (a point on the terrain it describes)."""
        if self._deswath:
            return parsing.build_mosaic_transformer(self._mosaic_points)
        rows, heights, widths = self._stack
        parts = [
            parsing.build_transformer(points, timing, self._deburst)
            for points, timing in zip(self._points, self._swath_timings, strict=True)
        ]
        return parsing.build_stack_transformer(parts, rows, heights, widths)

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
        opened = [
            self._open_swath(name, starts, timing, tile, overview)
            for name, starts, timing in zip(self._swath_names, self._swath_starts, self._swath_timings, strict=True)
        ]
        tw, th = (tile, tile) if isinstance(tile, int) else tile
        images = [im for im, _ in opened]
        merged = merge_swaths(images, *self._layout, self._valid) if self._deswath else stack_swaths(images)
        da = merged.chunk({"band": -1, "x": tw, "y": th})
        da.set_close(lambda: [raster.close() for _, raster in opened])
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
