"""Check ``connector.open`` against the live services (a pytest run cannot rely
on the network)::

    uv run python tests/live_streaming.py [sentinel-1-grd sentinel-2-l1c]

For each source it searches one scene over Bavaria, opens it, reads one 256 px
patch from the middle and a thumbnail, and prints how long that took."""

from __future__ import annotations

import datetime
import sys
import time
import traceback

import satimg
from satimg import get_connector

AOI = {"type": "Point", "coordinates": [11.0, 48.0]}  # Bavaria: all the optical and C-band sources pass over
END = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
RECENT = (END - datetime.timedelta(days=14), END)
#: the Zarr service lags the archive by days for Sentinel-2
OLDER = (END - datetime.timedelta(days=45), END - datetime.timedelta(days=14))
#: source -> (search area, time range, the environment variables it needs)
SOURCES = {
    "sentinel-1-grd": (AOI, RECENT, []),
    "sentinel-2-l1c": (AOI, OLDER, []),
}


def check(name: str) -> bool:
    import os

    area, (start, stop), needs = SOURCES[name]
    missing = [v for v in needs if not os.environ.get(v)]
    if missing:
        print(f"{name}: skipped, set {', '.join(missing)}")
        return True
    connector = get_connector(name)
    items = connector.search(area, start, stop)
    if not items:
        print(f"{name}: no scene found in the last 14 days")
        return True
    item = items[0]
    t0 = time.time()
    with connector.open(item) as product:
        opened = time.time() - t0
        patch = next(product.patches_at([(product.width // 2, product.height // 2)], size=256))
        values = patch.raw.values
        print(f"{name}: {item['id']}\n    {product} {product.width}x{product.height}, opened in {opened:.1f}s, "
              f"patch {values.shape} {values.dtype} max {values.max()} in {time.time() - t0:.1f}s")
        product.thumbnail()
        print(f"    thumbnail ok, total {time.time() - t0:.1f}s")
    return True


if __name__ == "__main__":
    ok = True
    for name in sys.argv[1:] or SOURCES:
        try:
            check(name)
        except Exception:
            ok = False
            print(f"{name}: FAILED")
            traceback.print_exc(limit=6)
    sys.exit(0 if ok else 1)
