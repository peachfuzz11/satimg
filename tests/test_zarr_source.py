"""Sentinel-1 GRD and Sentinel-2 L1C read from their EOPF Zarr stores.

The stores are built here, in the layout the service publishes (checked
against the live service: the S1 / S2 pixels equal the SAFE's, and the
geolocation, orbit, angle grids and transforms equal its XML), with random
pixels and the geometry of the test products. A local server stands in for
the service, so nothing here needs the network."""

import datetime
import functools
import http.server
import json
import threading
from pathlib import Path

import numcodecs
import numpy
import pytest
import rasterio

import satimg
from satimg.products.sentinel1.grd import sentinel1_grd_parsing as s1
from satimg.products.sentinel1.grd.sentinel1_grd_connector import Sentinel1GRDConnector
from satimg.products.sentinel2.l1c import sentinel2_l1c_parsing as s2
from satimg.products.sentinel2.l1c.sentinel2_l1c_connector import Sentinel2L1CConnector
from satimg.source.local_source import DirSource
from satimg.source.zarr_source import ZarrSource
from satimg.source.zarr_store import ZarrStore
from tests.conftest import PRODUCT_PATHS

BLOSC = {"id": "blosc", "cname": "zstd", "clevel": 3, "shuffle": 2, "blocksize": 0}


# -- a Zarr v2 store on disk -----------------------------------------------------
class Store:
    """Writes a Zarr v2 hierarchy with consolidated metadata. Only the chunks
    passed as ``written`` exist; the rest are absent, i.e. the fill value."""

    def __init__(self, root: Path):
        self.root = root
        self.meta = {".zgroup": {"zarr_format": 2}}

    def attrs(self, path: str, attrs: dict):
        self.meta[f"{path}/.zattrs" if path else ".zattrs"] = attrs

    def array(self, path, data=None, *, shape=None, dtype=None, chunks=None, written=None, attrs=None, fill=None):
        """``data`` whole (one chunk unless ``chunks``), or a ``shape`` with
        only the chunks in ``written`` -- ``{(i, j): array}`` -- present."""
        if data is not None:
            data = numpy.asarray(data)
            shape, dtype = data.shape, data.dtype
            chunks = chunks or shape
        chunks = tuple(chunks)
        self.meta[f"{path}/.zarray"] = {
            "zarr_format": 2, "shape": list(shape), "chunks": list(chunks), "dtype": numpy.dtype(dtype).str,
            "compressor": BLOSC, "fill_value": fill, "filters": None, "order": "C",
        }
        if attrs:
            self.meta[f"{path}/.zattrs"] = attrs
        if data is not None:
            written = {}
            for index in numpy.ndindex(*[-(-s // c) for s, c in zip(shape, chunks)]):
                block = numpy.zeros(chunks, dtype=dtype)
                sel = tuple(slice(i * c, min((i + 1) * c, s)) for i, c, s in zip(index, chunks, shape))
                block[tuple(slice(0, s.stop - s.start) for s in sel)] = data[sel]
                written[index] = block
        for index, block in written.items():
            target = self.root / path / ".".join(map(str, index))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(numcodecs.Blosc(cname="zstd", clevel=3, shuffle=2).encode(numpy.ascontiguousarray(block)))

    def finish(self):
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / ".zmetadata").write_text(json.dumps({"metadata": self.meta, "zarr_consolidated_format": 1}))
        (self.root / ".zgroup").write_text(json.dumps({"zarr_format": 2}))


@pytest.fixture
def http_root(tmp_path):
    """A server of ``tmp_path``; returns its base URL."""
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    handler = functools.partial(Quiet, directory=str(tmp_path))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def _skip_without(key):
    if not PRODUCT_PATHS[key].exists():
        pytest.skip(f"test product missing: {PRODUCT_PATHS[key]}")


# -- the reader ------------------------------------------------------------------
def test_store_reads_slices_across_chunks_and_fills_missing_chunks(tmp_path, http_root):
    data = numpy.arange(50 * 70, dtype="<u2").reshape(50, 70)
    store = Store(tmp_path / "a.zarr")
    store.array("g/x", data, chunks=(16, 32), fill=0)
    store.array("g/gone", shape=(40, 40), dtype="<f4", chunks=(20, 20), written={(0, 0): numpy.ones((20, 20), "<f4")}, fill="NaN")
    store.attrs("g", {"k": 1})
    store.finish()
    zarr = ZarrStore(f"{http_root}/a.zarr")
    x = zarr.array("g/x")
    assert x.shape == (50, 70) and x.chunks == (16, 32) and zarr.attrs("g") == {"k": 1}
    numpy.testing.assert_array_equal(x[10:40, 20:60], data[10:40, 20:60])
    numpy.testing.assert_array_equal(x[3:48:7, 5:69:9], data[3:48:7, 5:69:9])  # strided, over chunk borders
    numpy.testing.assert_array_equal(x[-1], data[-1])
    numpy.testing.assert_array_equal(x[:], data)  # edge chunks are stored padded
    gone = zarr.array("g/gone")[:]
    assert (gone[:20, :20] == 1).all() and numpy.isnan(gone[20:, :]).all()
    assert zarr.children() == ["g"] and zarr.children("g") == ["gone", "x"]
    assert zarr.exists("g/x") and not zarr.exists("g/nope")


# -- Sentinel-1 ------------------------------------------------------------------
S1_NAME = "S1A_IW_GRDH_1SDV_20210102T224803_20210102T224828_035965_04368F_4953"


def _s1_store(tmp_path, rng):
    """A GRD store with the geometry of the Sentinel-1 test product; returns
    ``(store root, {pol: written chunk})`` -- the chunk at (8, 12), 1024 px."""
    local = DirSource(str(PRODUCT_PATHS["sentinel1_iw"]))
    meta = s1.read_manifest(local)
    points, attrs, shape = s1.read_geolocation(local, s1.annotation_file(local), meta["timestamp"])
    rows = sorted({p["row"] for p in points})
    cols = sorted({p["col"] for p in points})
    grid = lambda name: numpy.array([[next(p[name] for p in points if p["row"] == r and p["col"] == c) for c in cols] for r in rows])

    store = Store(tmp_path / f"{S1_NAME}.zarr")
    store.attrs("", {"stac_discovery": {"geometry": meta["footprint"]["geometry"], "properties": {
        "datetime": meta["timestamp"].isoformat() + "Z"}}})
    chunks = {}
    for pol in ("VV", "VH"):
        group = f"S01SIWGRD_X_{pol}"
        chunks[pol.lower()] = rng.integers(1, 5000, (1024, 1024)).astype("<u2")
        store.array(f"{group}/measurements/grd", shape=shape, dtype="<u2", chunks=(1024, 1024),
                    written={(8, 12): chunks[pol.lower()]}, fill=0)
        store.attrs(group, {"other_metadata": {
            "general_annotation": {"product_information": {"pass": attrs["pass"], "platform_heading": attrs["platform_heading"]}},
            "image_annotation": {"image_information": {
                "incidence_angle_mid_swath": attrs["incidence_angle_mid_swath"],
                "azimuth_pixel_spacing": attrs["azimuth_pixel_spacing"],
                "range_pixel_spacing": attrs["range_pixel_spacing"]}}}})
        gcp = f"{group}/conditions/gcp"
        store.array(f"{gcp}/line", numpy.array(rows, "<i4"))
        store.array(f"{gcp}/pixel", numpy.array(cols, "<i4"))
        for name, array in {"latitude": "latitude", "longitude": "longitude", "height": "height", "incidence_angle": "incidence_angle",
                            "elevation_angle": "elevation_angle", "slant_range_time": "slant_range_time_gcp"}.items():
            store.array(f"{gcp}/{array}", grid(name).astype("<f8"))
        orbit = f"{group}/conditions/orbit"
        epoch = meta["timestamp"] - datetime.timedelta(seconds=100)
        store.array(f"{orbit}/azimuth_time", ((numpy.array(attrs["orbit"]["times"]) + 100) * 1e6).round().astype("<i8"),
                    attrs={"units": f"microseconds since {epoch.isoformat(sep=' ')}"})
        store.array(f"{orbit}/position", numpy.array(attrs["orbit"]["positions"], "<f8"))
        store.array(f"{orbit}/velocity", numpy.array(attrs["orbit"]["velocities"], "<f8"))
    store.finish()
    return chunks


def test_sentinel1_grd_opens_from_its_zarr_store(tmp_path, http_root):
    _skip_without("sentinel1_iw")
    chunks = _s1_store(tmp_path, numpy.random.default_rng(1))
    zarr = ZarrSource(ZarrStore(f"{http_root}/{S1_NAME}.zarr"), f"{S1_NAME}.SAFE")
    with satimg.open(zarr) as remote, satimg.open(str(PRODUCT_PATHS["sentinel1_iw"])) as local:
        assert type(remote) is type(local) and remote.mode == "IW"
        assert (remote.width, remote.height) == (local.width, local.height)
        assert list(remote.raw.band.values) == ["VV", "VH"]
        window = remote.raw.isel(y=slice(8192, 8192 + 64), x=slice(12288, 12288 + 64)).values
        numpy.testing.assert_array_equal(window[0], chunks["vv"][:64, :64])
        numpy.testing.assert_array_equal(window[1], chunks["vh"][:64, :64])
        assert remote.timestamp == local.timestamp
        assert remote.visual.shape[0] == 1
        # the same geometry: where a pixel is on the ground, and the metadata fields
        for row, col in [(100, 200), (9000, 13000)]:
            numpy.testing.assert_allclose(remote.transformer.rowcol_to_latlon([(row, col)]), local.transformer.rowcol_to_latlon([(row, col)]), atol=1e-5)
        assert list(remote.metadata.fields) == list(local.metadata.fields)
        for key in ("times", "positions", "velocities"):
            numpy.testing.assert_allclose(remote.metadata.attrs["orbit"][key], local.metadata.attrs["orbit"][key], atol=1e-6)
        assert remote.visual_overviews == [1, 2, 4, 8, 16, 32]
        assert remote.visual_overview(32).shape[0] == 1


# -- Sentinel-2 ------------------------------------------------------------------
S2_NAME = "S2A_MSIL1C_20220114T103401_N0301_R108_T33UUB_20220114T123457"
_BANDS = ("b01", "b02", "b03", "b04", "b05", "b06", "b07", "b08", "b8a", "b09", "b10", "b11", "b12")


def _s2_store(tmp_path, rng):
    """An L1C store with the grids of the Sentinel-2 test product, random
    pixels in the chunk at the 3072..4096 (10 m) corner; returns the chunks."""
    local = DirSource(str(PRODUCT_PATHS["sentinel2_l1c"]))
    mtd, tl = s2.parse_mtd(local), s2.parse_tl(local)
    store = Store(tmp_path / f"{S2_NAME}.zarr")
    store.attrs("", {
        "stac_discovery": {"geometry": mtd["footprint"]["geometry"], "properties": {
            "datetime": "2022-01-14T10:34:01.024Z", "proj:code": tl["crs"].to_string()}},
        "other_metadata": {
            "mean_sensing_time": tl["timestamp"].isoformat() + "Z",
            "band_description": {n[1:].upper(): {"central_wavelength": w} for n, w in zip(_BANDS, mtd["wavelengths"])}},
    })
    pixel = {"10": 10, "20": 20, "60": 60}
    for res, gsd in pixel.items():
        t, (h, w) = tl["transforms"][gsd], tl["pixel_shapes"][gsd]
        store.array(f"measurements/reflectance/r{res}m/x", (t.c + gsd * (numpy.arange(w) + 0.5)).astype("<f4"))
        store.array(f"measurements/reflectance/r{res}m/y", (t.f - gsd * (numpy.arange(h) + 0.5)).astype("<f4"))
    chunks, size = {}, {10: 1024, 20: 512, 60: 256}
    for name in _BANDS:
        gsd = s2.BAND_GSD_M[name.upper()]
        index = (3072 * 10 // gsd) // size[gsd]
        block = rng.integers(1000, 9000, (size[gsd], size[gsd])).astype("<u2")
        chunks[name] = block
        store.array(f"measurements/reflectance/r{gsd}m/{name}", shape=tl["pixel_shapes"][gsd], dtype="<u2",
                    chunks=(size[gsd], size[gsd]), written={(index, index): block}, fill=0,
                    attrs={"scale_factor": 0.0001, "add_offset": -0.1})
    sun = numpy.stack([tl["grids"]["sun_zenith"], tl["grids"]["sun_azimuth"]])
    view = numpy.full((13, 7, 2, *tl["grids"]["view_zenith"].shape), numpy.nan)
    view[:, 0, 0], view[:, 0, 1] = tl["grids"]["view_zenith"], tl["grids"]["view_azimuth"]
    store.array("conditions/geometry/sun_angles", sun)
    store.array("conditions/geometry/viewing_incidence_angles", view)
    store.array("conditions/geometry/mean_sun_angles", numpy.array([tl["attrs"]["mean_sun_zenith"], tl["attrs"]["mean_sun_azimuth"]]))
    store.finish()
    return chunks


def test_sentinel2_l1c_opens_from_its_zarr_store(tmp_path, http_root):
    _skip_without("sentinel2_l1c")
    chunks = _s2_store(tmp_path, numpy.random.default_rng(2))
    zarr = ZarrSource(ZarrStore(f"{http_root}/{S2_NAME}.zarr"), f"{S2_NAME}.SAFE")
    with satimg.open(zarr) as remote, satimg.open(str(PRODUCT_PATHS["sentinel2_l1c"])) as local:
        assert type(remote) is type(local)
        assert list(remote.raw.band.values) == list(local.raw.band.values)
        numpy.testing.assert_allclose(remote.raw.wavelength_nm, local.raw.wavelength_nm)
        assert remote.timestamp == local.timestamp
        assert (remote.width, remote.height) == (local.width, local.height) == (10980, 10980)
        window = remote.raw.isel(y=slice(3072, 3072 + 40), x=slice(3072, 3072 + 40)).values
        names = list(remote.raw.band.values)
        numpy.testing.assert_array_equal(window[names.index("B04")], chunks["b04"][:40, :40])
        # a 20 m band and a 60 m band, on the 10 m grid by nearest neighbour
        b11 = numpy.kron(chunks["b11"][:20, :20], numpy.ones((2, 2), "<u2"))
        numpy.testing.assert_array_equal(window[names.index("B11")], b11)
        b10 = numpy.kron(chunks["b10"][:7, :7], numpy.ones((6, 6), "<u2"))[:40, :40]
        numpy.testing.assert_array_equal(window[names.index("B10")], b10)
        # the true-colour image, computed from the reflectances
        rgb = numpy.stack([chunks[b][:40, :40] for b in ("b04", "b03", "b02")]).astype(float)
        expected = numpy.clip(numpy.floor((rgb * 0.0001 - 0.1) * 255 / 0.357 + 0.5), 0, 255)
        got = remote.visual.isel(y=slice(3072, 3072 + 40), x=slice(3072, 3072 + 40)).values
        # (a value on a rounding tie may land one grey level apart, as it does against ESA's own image)
        assert got.dtype == numpy.uint8 and numpy.abs(got.astype(int) - expected).max() <= 1
        # the same grids and ground positions
        for name in local.metadata.fields:
            numpy.testing.assert_allclose(remote.metadata[name].grid, local.metadata[name].grid, equal_nan=True)
        numpy.testing.assert_allclose(remote.transformer.rowcol_to_latlon([(500, 700)]), local.transformer.rowcol_to_latlon([(500, 700)]), atol=1e-9)
        assert remote.visual_overviews == [1, 2, 4, 8, 16, 32]


# -- the connector -----------------------------------------------------------------
@pytest.fixture
def eopf(tmp_path, http_root, monkeypatch):
    """The EOPF STAC, serving items from ``tmp_path``."""
    monkeypatch.setattr("satimg.connectors.copernicus_dataspace_connector.CopernicusDataspaceConnector.EOPF_STAC", http_root)

    def add(collection, name):
        item = tmp_path / "collections" / collection / "items" / name
        item.parent.mkdir(parents=True, exist_ok=True)
        item.write_text(json.dumps({"id": name, "assets": {"product": {"href": f"{http_root}/{name}.zarr"}}}))
        # the search over the collection's items: every product it has, whatever the time window
        (item.parent / "index.html").write_text(json.dumps({"features": [
            json.loads(f.read_text()) for f in item.parent.iterdir() if f.name != "index.html"]}))

    return add


def test_connector_opens_a_product_from_the_zarr_service(tmp_path, eopf):
    _skip_without("sentinel1_iw")
    _s1_store(tmp_path, numpy.random.default_rng(3))
    eopf("sentinel-1-l1-grd", S1_NAME)
    # the Data Space's item carries the ".SAFE" id; no credentials, no S3 keys
    with Sentinel1GRDConnector().open({"id": f"{S1_NAME}.SAFE", "assets": {}}) as product:
        assert isinstance(product._source, ZarrSource) and product.raw.shape[0] == 2


def test_connector_without_the_product_in_the_service(eopf):
    eopf("sentinel-2-l1c", "S2A_MSIL1C_20990101T000000_N0500_R002_T01AAA_20990101T000000")  # another tile's
    item = {"id": "S2A_MSIL1C_20990101T000000_N0500_R001_T01AAA_20990101T000000.SAFE", "assets": {}}
    with pytest.raises(LookupError, match="not in the EOPF"):
        Sentinel2L1CConnector().open(item)


def test_connector_of_a_collection_not_in_zarr_cannot_open():
    from satimg.products.sentinel3.olci.sentinel3_olci_connector import Sentinel3OLCIConnector

    with pytest.raises(NotImplementedError):
        Sentinel3OLCIConnector().open({"id": "x", "assets": {}})


def test_connector_finds_the_reprocessed_product_by_its_acquisition(tmp_path, eopf):
    """The Data Space's Sentinel-1 id has its own closing hash and ``_COG``;
    the service's has another; Sentinel-2's baseline and generation time may differ."""
    _skip_without("sentinel1_iw")
    _s1_store(tmp_path, numpy.random.default_rng(4))
    eopf("sentinel-1-l1-grd", S1_NAME)
    cdse_id = S1_NAME.rsplit("_", 1)[0] + "_AAAA_COG"
    found = Sentinel1GRDConnector()._zarr_store({"id": cdse_id})
    assert found is not None and found[1] == f"{S1_NAME}.SAFE"
    s2_name = "S2A_MSIL1C_20220114T103401_N0400_R108_T33UUB_20220115T000000"
    eopf("sentinel-2-l1c", s2_name)
    assert Sentinel2L1CConnector()._zarr_store({"id": S2_NAME + ".SAFE"})[1] == f"{s2_name}.SAFE"
