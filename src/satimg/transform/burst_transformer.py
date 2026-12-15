"""Georeferencing of a burst-stacked image (Sentinel-1 TOPS SLC)."""

from __future__ import annotations

import numpy

from satimg.transform.gcp_transformer import GCPTransformer
from satimg.transform.transformer import Coords, Transformer
from satimg.transform.transformer_utils import as_n2


class BurstTransformer(Transformer):
    """Coordinate conversion for an image stacked from bursts, which overlap
    in time but not in the image: burst ``b`` holds ``lines`` lines, the first
    at ``starts[b]`` (in line-times from the first burst's start), and the next
    burst starts fewer than ``lines`` line-times later, so a ground point near a
    burst's end is also near the next one's start. Lines are not linear in
    ground position across the stack -- fitting them straight (as a
    :class:`~satimg.transform.gcp_transformer.GCPTransformer` does) drifts
    by up to the overlap (a couple of kilometres on Sentinel-1) within every burst.

    ``timed`` is a :class:`~satimg.transform.gcp_transformer.GCPTransformer`
    whose rows are azimuth time in line-times instead of image lines. A line
    is placed at its burst's start plus its line within the burst; a point is
    placed in the burst whose middle is nearest in time, where the data is best.
    """

    def __init__(self, timed: GCPTransformer, starts, lines: int):
        self._timed = timed
        self._starts = numpy.asarray(starts, dtype=float)
        self._lines = int(lines)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(bursts={len(self._starts)}, lines={self._lines}, {self._timed})"

    def _row_to_time(self, rows: numpy.ndarray) -> numpy.ndarray:
        burst = numpy.clip(numpy.floor(rows / self._lines).astype(int), 0, len(self._starts) - 1)
        return self._starts[burst] + (rows - burst * self._lines)

    def _time_to_row(self, times: numpy.ndarray) -> numpy.ndarray:
        middles = self._starts + (self._lines - 1) / 2
        burst = numpy.abs(times[:, None] - middles[None, :]).argmin(axis=1)
        return burst * self._lines + (times - self._starts[burst])

    def rowcol_to_latlon(self, coords: Coords) -> numpy.ndarray:
        rc = as_n2(coords)
        return self._timed.rowcol_to_latlon(numpy.column_stack((self._row_to_time(rc[:, 0]), rc[:, 1])))

    def latlon_to_rowcol(self, coords: Coords) -> numpy.ndarray:
        tc = self._timed.latlon_to_rowcol(coords)
        return numpy.column_stack((self._time_to_row(tc[:, 0]), tc[:, 1]))

    def to_dict(self) -> dict:
        return {**self._timed.to_dict(), "bursts": {"starts": self._starts.tolist(), "lines": self._lines}}

    @classmethod
    def from_dict(cls, data: dict) -> BurstTransformer:
        return cls(GCPTransformer.from_dict(data), data["bursts"]["starts"], data["bursts"]["lines"])
