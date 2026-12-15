"""Sentinel-1 SLC (IW) from the Alaska Satellite Facility.

``search`` is anonymous; ``download`` needs a free NASA Earthdata Login (see
:mod:`satimg.connectors.asf_connector`) and writes the product's own zip --
four to eight GB for an IW scene -- which ``satimg.open`` reads as it is::

    connector = get_connector("sentinel-1-slc-asf")
    items = connector.search(ids=["S1B_IW_SLC__1SDV_20200407T185759_20200407T185826_021042_027EAA_ABCD"])
    connector.download(items[0], "/data/scene.zip")
"""

from __future__ import annotations

from satimg.connectors.asf_connector import ASFConnector


class Sentinel1SLCASFConnector(ASFConnector):
    """IW ``SLC`` products of Sentinel-1A, -1B and -1C. Pass
    ``platform="S1B"`` (an ASF search parameter) to ``search`` for one of them."""

    collection = "sentinel-1-slc-asf"
    DATASET = "SENTINEL-1"
    PROCESSING_LEVEL = "SLC"
    SEARCH_DEFAULTS = {"beamMode": "IW"}
