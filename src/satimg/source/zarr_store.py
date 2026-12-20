"""A minimal reader for Zarr v2 stores over HTTP.

The EOPF Sentinel Zarr samples (``stac.core.eopf.eodc.eu``) are Zarr v2,
Blosc-compressed. GDAL's Zarr driver cannot decode Blosc, and the ``zarr``
package would drag in an async HTTP stack, so this reads the little that is
needed itself: the consolidated ``.zmetadata`` (one request for the whole tree),
and chunk files on demand. Chunks decode through ``numcodecs``.

Only what these products use is supported: fixed-size numeric chunks, C order,
``blosc`` / ``zlib`` / ``gzip`` or no compression, no filters.
"""

from __future__ import annotations

import json
import threading
from functools import cached_property
from itertools import product as cartesian

import numcodecs
import numpy
import requests
from requests.adapters import HTTPAdapter


def _session() -> requests.Session:
    session = requests.Session()
    # the dask threads fetching chunks in parallel share the pool
    adapter = HTTPAdapter(pool_connections=8, pool_maxsize=32, max_retries=3)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


class ZarrStore:
    """The Zarr v2 hierarchy at ``root`` (a URL), read through its
    consolidated metadata."""

    def __init__(self, root: str, session: requests.Session | None = None):
        self.root = root.rstrip("/")
        self._session = session or _session()
        self._lock = threading.Lock()

    def get(self, key: str) -> bytes | None:
        """The object at ``key``, or None if the store has none (a chunk that
        was never written is the fill value)."""
        response = self._session.get(f"{self.root}/{key}", timeout=60)
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return response.content

    @cached_property
    def _metadata(self) -> dict:
        raw = self.get(".zmetadata")
        if raw is None:
            raise FileNotFoundError(f"{self.root} has no consolidated .zmetadata")
        return json.loads(raw)["metadata"]

    def attrs(self, path: str = "") -> dict:
        """The ``.zattrs`` of the group or array at ``path`` (``""`` is the root)."""
        return self._metadata.get(_join(path, ".zattrs"), {})

    def exists(self, path: str) -> bool:
        return _join(path, ".zarray") in self._metadata or _join(path, ".zgroup") in self._metadata

    def children(self, path: str = "") -> list[str]:
        """The names directly under the group at ``path``."""
        prefix = f"{path.strip('/')}/" if path.strip("/") else ""
        names = {
            key[len(prefix):].split("/", 1)[0]
            for key in self._metadata
            if key.startswith(prefix) and "/" in key[len(prefix):]
        }
        return sorted(names)

    def array(self, path: str) -> "ZarrArray":
        meta = self._metadata.get(_join(path, ".zarray"))
        if meta is None:
            raise KeyError(f"{self.root} has no array {path}")
        return ZarrArray(self, path.strip("/"), meta, self.attrs(path))


def _join(path: str, name: str) -> str:
    path = path.strip("/")
    return f"{path}/{name}" if path else name


class ZarrArray:
    """One array: numpy-style slicing (basic slices and integers) that reads
    only the chunks it touches. Quacks enough like an array for
    ``dask.array.from_array``."""

    def __init__(self, store: ZarrStore, path: str, meta: dict, attrs: dict):
        if meta.get("zarr_format") != 2:
            raise NotImplementedError(f"{path}: only Zarr v2 is supported")
        if meta.get("filters"):
            raise NotImplementedError(f"{path}: Zarr filters are not supported")
        if meta.get("order", "C") != "C":
            raise NotImplementedError(f"{path}: only C-ordered chunks are supported")
        self._store = store
        self.path = path
        self.attrs = attrs
        self.shape = tuple(meta["shape"])
        self.chunks = tuple(meta["chunks"])
        self.dtype = numpy.dtype(meta["dtype"])
        self.ndim = len(self.shape)
        self._fill = meta.get("fill_value")
        self._sep = meta.get("dimension_separator", ".")
        compressor = meta.get("compressor")
        self._codec = numcodecs.get_codec(compressor) if compressor else None

    def __repr__(self) -> str:
        return f"ZarrArray({self.path!r}, shape={self.shape}, chunks={self.chunks}, dtype={self.dtype})"

    def _chunk(self, index: tuple[int, ...]) -> numpy.ndarray:
        """The chunk at grid position ``index``, always full-size (edge chunks
        are stored padded)."""
        raw = self._store.get(f"{self.path}/{self._sep.join(map(str, index))}")
        if raw is None:
            fill = 0 if self._fill in (None, "NaN") and self.dtype.kind != "f" else (numpy.nan if self._fill == "NaN" else self._fill)
            return numpy.full(self.chunks, fill, dtype=self.dtype)
        if self._codec is not None:
            raw = self._codec.decode(raw)
        return numpy.frombuffer(raw, dtype=self.dtype).reshape(self.chunks)

    def __getitem__(self, key) -> numpy.ndarray:
        if not isinstance(key, tuple):
            key = (key,)
        key = key + (slice(None),) * (self.ndim - len(key))
        ranges, squeeze = [], []
        for k, n in zip(key, self.shape):
            if isinstance(k, (int, numpy.integer)):
                k = int(k) + n if k < 0 else int(k)
                ranges.append(range(k, k + 1))
                squeeze.append(True)
            elif isinstance(k, slice):
                ranges.append(range(*k.indices(n)))
                squeeze.append(False)
            else:
                raise TypeError(f"unsupported index {k!r}: only integers and slices")
        out = numpy.empty([len(r) for r in ranges], dtype=self.dtype)
        if out.size:
            # per axis: the chunks that hold any wanted position, and where in
            # the chunk and in the output each lands
            axes = []
            for r, c in zip(ranges, self.chunks):
                hit = {}
                for out_i, pos in enumerate(r):
                    hit.setdefault(pos // c, ([], []))
                    hit[pos // c][0].append(pos % c)
                    hit[pos // c][1].append(out_i)
                axes.append(hit)
            for combo in cartesian(*[sorted(a) for a in axes]):
                chunk = self._chunk(combo)
                src = numpy.ix_(*[axes[i][c][0] for i, c in enumerate(combo)])
                dst = numpy.ix_(*[axes[i][c][1] for i, c in enumerate(combo)])
                out[dst] = chunk[src]
        return out.reshape([n for n, s in zip(out.shape, squeeze) if not s])

    def __array__(self, dtype=None, copy=None):
        data = self[tuple(slice(None) for _ in self.shape)]
        return data if dtype is None else data.astype(dtype)
