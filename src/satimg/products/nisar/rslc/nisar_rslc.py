"""NISAR L1 RSLC (range-Doppler single-look complex) reader."""

from __future__ import annotations

from functools import cached_property

import numpy
import PIL.Image
import rasterio
import xarray

from satimg.metadata.metadata import Metadata
from satimg.products.nisar.rslc import nisar_rslc_parsing as parsing
from satimg.readers.hdf5 import open_h5
from satimg.readers.raster import keep_open, merge_bands
from satimg.readers.thumbnail import THUMBNAIL_SIZE, load_thumbnail
from satimg.readers.vrt import gcps, vrt
from satimg.registry import register
from satimg.sar_orbit_geometry import SAROrbitGeometry
from satimg.sar_product import SARProduct
from satimg.source.source import Source
from satimg.tiling import as_band_yx, label_bands

#: where the visual's sigmoid stretch is centred / how steep it is (dB), as for
#: :class:`~satimg.products.nisar.gcov.nisar_gcov.NisarGCOV`.
_VISUAL_CENTRE_DB = -15.0
_VISUAL_SLOPE = 0.25


@register(r"^NISAR_L1_[A-Z]{2}_RSLC_\d{3}_\d{3}_[AD]_\d{3}_.*?(\.h5)?$")
class NisarRSLC(SARProduct):
    """A NISAR L-band RSLC granule -- one ``.h5`` file, opened directly (or
    from a zip holding it).

    ``raw`` holds the single-look complex image of frequency A, one
    ``complex64`` band per polarisation (``HH``, ``HV``, ...), in radar
    geometry: a row is a line of constant zero-Doppler time (increasing
    down the image), a column a slant range (increasing to the right). The
    80 m frequency-B layers are not read. ``visual`` is a dB sigmoid
    stretch of the mean power, one greyscale band, as for the GCOV.

    ``transformer`` is fitted to the product's geolocation cube at sea level;
    ``metadata`` carries the cube's fields sampled there (``incidence_angle``,
    ``elevation_angle``, ``slant_range``, the ``los_*`` / ``along_track_*``
    unit vectors) and ``attrs["orbit"]`` the orbit state vectors, which the
    moving-target correction and heading conversions
    (:class:`~satimg.sar_product.SARProduct`) work from.
    """

    @classmethod
    def scene_key(cls, name: str) -> str | None:
        return parsing.scene_key(name)

    def __init__(self, source: Source):
        super().__init__(source)
        self._h5 = parsing.find_h5(self._source)
        with open_h5(self._source, self._h5) as h5:
            ident = parsing.read_identification(h5)
            epoch = ident["timestamp"]
            swath = parsing.read_swath(h5, epoch)
            cube = parsing.read_geolocation(h5, swath, epoch)
            orbit = parsing.orbit(h5, epoch, parsing.ORBIT)
        self._timestamp = epoch
        self._footprint = ident["footprint"]
        self._pols = swath["pols"]
        self._grid = swath["grid"]
        attrs = {
            **ident["attrs"],
            "polarisations": list(self._pols),
            "frequency": swath["frequency"],
            "slant_range_spacing": swath["range_step"],
            "zero_doppler_time_spacing": swath["time_step"],
            "orbit": orbit,
        }
        fields = {
            name: (cube["rows"], cube["cols"], cube[name], units)
            for name, units in {**parsing.CUBE_FIELDS, **parsing.PLANE_FIELDS}.values()
            if name in cube
        }
        self._geometry = SAROrbitGeometry(parsing.build_transformer(cube["points"]), fields, attrs, swath["shape"])

    # -- pixels ----------------------------------------------------------------
    @cached_property
    def _pol_paths(self) -> list[str]:
        shape = (self.height, self.width)
        points = gcps(self.transformer, shape)
        return [
            vrt(parsing.gdal_path(self._source, self._h5, f"{self._grid}/{pol}"), shape, gcps=points, dtype="CFloat32")
            for pol in self._pols
        ]

    def _open_raw(self, tile: int | tuple[int, int], overview: int = 1) -> xarray.DataArray:
        merged = merge_bands(self._pol_paths, tile=tile, overview=overview)
        return keep_open(label_bands(as_band_yx(merged), self._pols), merged)

    def _render_visual(
        self, raw: xarray.DataArray, tile: int | tuple[int, int]
    ) -> xarray.DataArray:
        power = abs(raw) ** 2
        db = (10 * numpy.log10(power.where(power > 0))).mean("band")
        u8 = 255 / (1 + numpy.exp(-(db - _VISUAL_CENTRE_DB) * _VISUAL_SLOPE))
        u8 = u8.fillna(0).clip(0, 255).astype("uint8")
        return label_bands(as_band_yx(u8), ("amplitude",))

    def thumbnail(self) -> PIL.Image.Image:
        """A browse PNG shipped next to the ``.h5`` (as ASF serves them,
        ``<granule>*.png``) if there is one, else rendered from the first
        polarisation read decimated -- which still decodes every chunk of it,
        so a few seconds on a full frame."""
        stem = self._h5[: -len(".h5")]
        browse = sorted(n for n in self._source.listdir() if n.startswith(stem) and n.endswith(".png"))
        if browse:
            return load_thumbnail(self._source, browse[0], greyscale=True)
        scale = max(self.height, self.width) / max(THUMBNAIL_SIZE)
        shape = (max(1, round(self.height / scale)), max(1, round(self.width / scale)))
        with rasterio.open(self._pol_paths[0]) as src:
            slc = src.read(1, out_shape=shape)
        raw = xarray.DataArray(slc[numpy.newaxis], dims=("band", "y", "x"))
        img = PIL.Image.fromarray(self._render_visual(raw, shape).values[0], mode="L")
        return img.resize(THUMBNAIL_SIZE)

    # -- geometry ----------------------------------------------------------------
    def _read_metadata(self) -> Metadata:
        return self._geometry.metadata
