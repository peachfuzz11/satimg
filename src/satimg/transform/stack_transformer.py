"""Georeferencing of an image made of several images stacked one after another down it (the subswaths of a SLC)."""

from __future__ import annotations

import numpy

from satimg.transform.transformer import Coords, Transformer
from satimg.transform.transformer_utils import as_n2


class StackTransformer(Transformer):
    """Coordinate conversion for images stacked down one image: part ``i`` is ``heights[i]`` lines by ``widths[i]`` samples,
    its first line at line ``offsets[i]``, narrower parts padded on the right. A ``(row, col)`` is converted by the part
    whose lines it is on. The parts can overlap on the ground (the subswaths of a SLC do, in range), so a ground point is
    placed in the part it is most central in -- furthest from its image's edges, where the data is best -- the way a
    :class:`~satimg.transform.burst_transformer.BurstTransformer` places one in the burst nearest its middle."""

    def __init__(self, parts: list[Transformer], offsets, heights, widths):
        self._parts = list(parts)
        self._offsets = numpy.asarray(offsets, dtype=float)
        self._heights = numpy.asarray(heights, dtype=float)
        self._widths = numpy.asarray(widths, dtype=float)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(parts={len(self._parts)}, heights={self._heights.astype(int).tolist()})"

    def rowcol_to_latlon(self, coords: Coords) -> numpy.ndarray:
        rc = as_n2(coords)
        ends = self._offsets + self._heights
        part = numpy.clip(numpy.searchsorted(ends, rc[:, 0], side="right"), 0, len(self._parts) - 1)
        out = numpy.empty((len(rc), 2))
        for i in numpy.unique(part):
            at = part == i
            out[at] = self._parts[i].rowcol_to_latlon(numpy.column_stack((rc[at, 0] - self._offsets[i], rc[at, 1])))
        return out

    def latlon_to_rowcol(self, coords: Coords) -> numpy.ndarray:
        ll = as_n2(coords)
        found = [part.latlon_to_rowcol(ll) for part in self._parts]
        # how far each placement is from its image's middle, as a fraction of its half size
        off = numpy.stack(
            [
                numpy.maximum(
                    numpy.abs(rc[:, 0] - (h - 1) / 2) / (h / 2),
                    numpy.abs(rc[:, 1] - (w - 1) / 2) / (w / 2),
                )
                for rc, h, w in zip(found, self._heights, self._widths, strict=True)
            ]
        )
        best = off.argmin(axis=0)
        out = numpy.empty((len(ll), 2))
        for i, rc in enumerate(found):
            at = best == i
            out[at] = numpy.column_stack((rc[at, 0] + self._offsets[i], rc[at, 1]))
        return out

    def to_dict(self) -> dict:
        return {
            "stack": {
                "offsets": self._offsets.tolist(),
                "heights": self._heights.tolist(),
                "widths": self._widths.tolist(),
                "parts": [part.to_dict() for part in self._parts],
            }
        }

    @classmethod
    def from_dict(cls, data: dict) -> StackTransformer:
        from satimg.transform.transformer_factory import load_transformer

        s = data["stack"]
        return cls([load_transformer(p) for p in s["parts"]], s["offsets"], s["heights"], s["widths"])
