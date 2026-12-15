"""NISAR RSLC connector: search the ASF DAAC, download from NASA Earthdata.

As for :class:`~satimg.products.nisar.gcov.nisar_gcov_connector.NisarGCOVConnector`:
``search`` is anonymous, ``download`` needs a free NASA Earthdata Login (a
token, or a username and password -- passed, or in ``EARTHDATA_TOKEN`` /
``EARTHDATA_USERNAME`` / ``EARTHDATA_PASSWORD``) and writes the product's own
``.h5``. An RSLC is several GB.
"""

from __future__ import annotations

from satimg.connectors.asf_connector import ASFConnector


class NisarRSLCConnector(ASFConnector):
    """NISAR L-band RSLC granules from the ASF DAAC."""

    collection = "nisar-rslc"
    DATASET = "NISAR"
    PROCESSING_LEVEL = "RSLC"
