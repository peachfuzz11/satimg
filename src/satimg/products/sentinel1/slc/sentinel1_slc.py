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
from satimg.readers.deburst import plan as burst_plan
from satimg.readers.deswath import deswath as merge_swaths
from satimg.readers.deswath import layout as swath_layout
from satimg.readers.deswath import size as merged_size
from satimg.readers.deswath import strips as swath_strips
from satimg.readers.raster import keep_open, merge_bands
from satimg.readers.thumbnail import load_thumbnail
from satimg.registry import register
from satimg.sar_orbit_geometry import SAROrbitGeometry
from satimg.sar_product import SARProduct
from satimg.source.source import SharedSource, Source
from satimg.tiling import as_band_yx, label_bands


@register(r"^S1[ABCD]_(IW|EW)_SLC__1S[SD][HV]_\d{8}T\d{6}_\d{8}T\d{6}.*\.SAFE$")
class Sentinel1SLC(SARProduct):
    """Single-look-complex Sentinel-1, either acquisition mode: by default all of its subswaths as one image.

    A SLC is three (IW) or five (EW) subswaths, each its own image in its own slant-range geometry. By default
    (``deswath=None``) the reader merges them, deburst, into one continuous image (:attr:`swath` is
    ``"IW1+IW2+IW3"``): each is placed by its own first line (azimuth time) and first sample (slant-range time),
    rounded to the nearest, so nothing is resampled. In the range overlap of two the seam is the middle of the samples
    that hold data in both: each swath is padded with zeros at its ends (over a thousand samples at the near end on IW), so
    that is far less than the whole overlap. Lazy, like the deburst; what no swath covers is zero; the phases of different
    swaths are not aligned, so the image is for amplitude and power. ``metadata`` ``attrs`` then describe the swath in the middle of the image (``incidence_angle_mid_swath``, the pixel
    spacings), and ``attrs["by_swath"]`` keeps each swath's own: those, its bursts (``lines_per_burst``, ``burst_count``,
    ``burst_times``), ``first_line_time``, ``slant_range_time`` of its first sample, ``valid_samples``, where it sits in
    the merged image (``row``, ``col``, ``height``, ``width``) and the merged samples it ``supplies``. ``attrs["swaths"]``
    lists them, ``["first_line_time"]`` is the image's first line (every mode has it; so does ``["burst_times"]`` unless
    merged).
    ``swath=`` picks one subswath instead (:attr:`swaths` lists them), as does ``deswath=False`` (the first,
    ``IW1`` or ``EW1``)::

        source = satimg.source.source_factory.open_source(path)
        product = Sentinel1SLC(source, swath="IW2")

    ``burst=`` is one burst of a swath as acquired -- its lines, its own geometry (a line is a time from the burst's first
    line) and metadata (the swath's, with ``burst``, its ``first_line_time``, ``row`` where it starts in the deburst swath
    and ``supplies`` the lines of that image it is the source of) -- and :meth:`units` yields them all, or every swath, to
    loop over: the looks overlap, so a ship in an overlap is in two units.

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

    def __init__(
        self,
        source: Source,
        swath: str | None = None,
        deburst: bool | None = None,
        deswath: bool | None = None,
        burst: int | None = None,
    ):
        super().__init__(source)
        if burst is not None:  # one burst as acquired: neither coalesced nor merged
            if deswath or deburst:
                raise ValueError("burst= is one burst as acquired; it takes neither deburst=True nor deswath=True")
            deburst, deswath = False, False
        elif deburst is None:
            deburst = True
        if deswath is None:  # merge, unless one swath was asked for or the stacked image
            deswath = swath is None and deburst
        self._deburst, self._deswath, self._burst = deburst, deswath, burst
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
        points, first_attrs, shape = read[0][0]
        attrs = dict(first_attrs)  # a copy: the first swath's own attrs are kept for by_swath
        attrs |= {"swath": self._swath, "polarisations": [p.upper() for p in self._files[swaths[0]]]}
        timing = read[0][1]
        attrs |= {
            "lines_per_burst": timing["lines"],
            "burst_count": len(timing["burst_times"]),
            "azimuth_time_interval": timing["interval"],
            "first_line_time": timing["burst_times"][0].isoformat(),
            "burst_times": [t.isoformat() for t in timing["burst_times"]],
            "slant_range_time": timing["slant_range_time"],
            "valid_samples": list(timing["valid"]),
        }
        self._points, self._timing = points, timing
        if deswath:
            self._init_deswath(swaths, read, attrs)
            return
        if burst is not None:
            self._init_burst(burst, attrs, shape)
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

    @staticmethod
    def _swath_attrs(read, row: int, col: int, supplies: tuple[int, int], height: int, width: int) -> dict:
        """One swath's own metadata, and where it sits in the merged image: its first ``row`` and ``col``, the merged
        samples it ``supplies``, and its deburst ``height`` and ``width``."""
        (_, geo_attrs, _), timing = read
        return {
            **{k: v for k, v in geo_attrs.items() if k not in ("orbit", "pass", "platform_heading")},
            "lines_per_burst": timing["lines"],
            "burst_count": len(timing["burst_times"]),
            "burst_times": [t.isoformat() for t in timing["burst_times"]],
            "first_line_time": timing["burst_times"][0].isoformat(),
            "slant_range_time": timing["slant_range_time"],
            "valid_samples": list(timing["valid"]),
            "row": row, "col": col, "supplies": list(supplies), "height": height, "width": width,
        }

    def _init_burst(self, burst: int, attrs: dict, shape: tuple) -> None:
        """The geometry of one burst, as acquired: its line ``r`` is ``r`` line-times after the burst's first line, so the
        grid is a plain one on rows in the burst's own line-times. ``attrs`` keeps the swath's metadata, with the burst's
        own ``burst`` index and ``first_line_time``, and where it sits in the deburst swath (``row``, and the lines it
        ``supplies`` there; the rest of its lines are the neighbouring bursts' ground, seen again)."""
        timing = self._timing
        count = len(timing["burst_times"])
        if not 0 <= burst < count:
            raise ValueError(f"no burst {burst}; swath {self._swath} has {count}")
        starts = parsing.burst_starts(timing)
        run = next(((first, n) for b, first, n in burst_plan(starts, timing["lines"]) if b == burst), (0, 0))
        own = {**timing, "burst_times": [timing["burst_times"][burst]]}
        self._timing = own
        attrs |= {
            "burst": burst,
            "first_line_time": own["burst_times"][0].isoformat(),
            "deburst": False,
            "deswath": False,
            "row": int(round(starts[burst])),
            "supplies": [run[0], run[0] + run[1]],
        }
        self._geometry = SAROrbitGeometry(
            parsing.build_sea_level_transformer(self._points, attrs["range_pixel_spacing"], own, True),
            parsing.build_fields(parsing.line_time_points(self._points, own)),
            attrs,
            (timing["lines"], shape[1]),
        )

    def _init_deswath(self, swaths: list[str], read, attrs: dict) -> None:
        """The geometry of the swaths merged: each one deburst, then placed by its own first line and first sample.
        The swaths share their line time and range spacing (the first swath's are used)."""
        timings = [timing for _, timing in read]
        spacing = attrs["range_pixel_spacing"]
        starts = [parsing.burst_starts(t) for t in timings]
        heights = [coalesced_height(st, t["lines"]) for st, t in zip(starts, timings, strict=True)]
        widths = [geolocation[2][1] for geolocation, _ in read]
        rows, cols = swath_layout(
            [t["burst_times"][0] for t in timings], [t["slant_range_time"] for t in timings], timings[0]["interval"], spacing
        )
        self._valid = [t["valid"] for t in timings]
        seams = swath_strips(cols, widths, self._valid)
        self._layout = (rows, cols)
        self._swath_names = swaths
        self._swath_starts = starts
        self._swath_timings = timings
        self._mosaic_points = parsing.mosaic_points([g[0] for g, _ in read], timings, rows, cols, seams)
        grids = [parsing.build_fields(parsing.line_time_points(g[0], t)) for (g, _), t in zip(read, timings, strict=True)]
        fields = parsing.mosaic_fields(grids, rows, cols, seams)
        # what describes one swath -- the mid-swath incidence, the pixel spacings, the bursts -- is kept per swath, with
        # where the swath sits in the merged image; the scalars are the swath in the middle of it
        height, width = merged_size(rows, cols, heights, widths)
        mid = next(i for i, (first, stop) in enumerate(seams) if first <= width // 2 < stop)
        attrs |= read[mid][0][1] | {"swath": self._swath}
        for per_burst in ("lines_per_burst", "burst_count", "burst_times"):
            attrs.pop(per_burst)  # there are no bursts in the merged image: see by_swath
        attrs |= {
            "deburst": True,
            "deswath": True,
            "swaths": swaths,
            "first_line_time": min(t["burst_times"][0] for t in timings).isoformat(),
            "by_swath": {
                name: self._swath_attrs(read[i], rows[i], cols[i], seams[i], heights[i], widths[i])
                for i, name in enumerate(swaths)
            },
        }
        self._geometry = SAROrbitGeometry(
            parsing.build_mosaic_sea_level_transformer(self._mosaic_points, spacing),
            fields, attrs, (height, width),
        )

    @property
    def swath(self) -> str:
        """The subswath this product is -- ``IW1``, ``EW3``, ... -- or every one, joined: ``"IW1+IW2+IW3"``."""
        return self._swath

    @property
    def swaths(self) -> list[str]:
        """The subswaths the product holds, for ``swath=``."""
        return list(self._files)

    def units(self, by: str = "burst"):
        """Every piece of the product as its own :class:`Sentinel1SLC`, one swath after the other -- the loop to run a
        detector over when what matters is each look at the sea and not one seamless image: ``by="burst"`` yields every
        burst of every swath as acquired (``burst=``), ``by="swath"`` every deburst swath. Each unit has its own metadata,
        transformer and ``raw``, and shares this product's source (closing a unit leaves it open).

        The pieces overlap -- a burst in time (about a tenth), a swath in range -- so a ship in an overlap is in two units,
        seen twice, a few seconds apart: geocode the detections (``transformer``) and merge those on the same spot. The
        attrs of a burst say which of its lines are the ones the deburst image takes from it (``supplies``) and where it
        starts in that image (``row``)."""
        if by not in ("burst", "swath"):
            raise ValueError(f"by is 'burst' or 'swath', not {by!r}")
        if self._burst is not None:
            yield self
            return
        for name in self._swath_names if self._deswath else [self._swath]:
            if by == "swath":
                yield Sentinel1SLC(SharedSource(self._source), swath=name, deburst=self._deburst, deswath=False)
                continue
            count = len(parsing.read_timing(self._source, next(iter(self._files[name].values()))["annotation"])["burst_times"])
            for b in range(count):
                yield Sentinel1SLC(SharedSource(self._source), swath=name, burst=b)

    @cached_property
    def terrain_transformer(self):
        """The geolocation grid as the product ships it: each point's latitude / longitude at the grid's own ``height``
        (a DEM's, about 0 m over the sea). :attr:`transformer`, the default, is the same grid for a target on the sea
        surface, where a ship is; this one is for a target at the grid's height (a point on the terrain it describes)."""
        if self._deswath:
            return parsing.build_mosaic_transformer(self._mosaic_points)
        return parsing.build_transformer(self._points, self._timing, self._deburst or self._burst is not None)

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
        if self._burst is not None:
            lines, first = self._timing["lines"], self._burst * self._timing["lines"]
            stacked, merged = self._open_swath(self._swath, None, self._timing, tile, overview)
            da = stacked.isel(y=slice(first, first + lines))
            return keep_open(da.assign_coords(y=numpy.arange(lines) + 0.5), merged)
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
