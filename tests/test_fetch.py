"""Download limits of fetch_composite.py, and its composite and count layer, on synthetic data (no network)."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
import xarray as xr
import yaml

REPO = Path(__file__).resolve().parents[1]
BANDS = ["blue", "green", "red", "nir", "swir16", "swir22"]
ITEM_IDS = ["S2B_44QPL_20241205_0_L2A", "S2A_44QPL_20241210_0_L2A"]


def load_fetch():
    spec = importlib.util.spec_from_file_location("fetch_composite", REPO / "scripts" / "data" / "fetch_composite.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_item(item_id):
    band = {"raster:bands": [{"scale": 0.0001, "offset": -0.1}]}
    props = {
        "datetime": "2024-12-05T05:20:00Z",
        "eo:cloud_cover": 12.5,
        "s2:product_uri": "S2B_MSIL2A_20241205T051139_N0511_R033_T44QPL_20241205T074602.SAFE",
        "s2:processing_baseline": "05.11",
        "updated": "2024-12-06T00:00:00Z",
    }
    return SimpleNamespace(id=item_id, properties=props, assets={b: SimpleNamespace(extra_fields=band) for b in BANDS})


def fake_scenes(n_time=3, size=8):
    """Raw DNs of a small UTM grid: scene 0 cloudy at (0, 0), band DN 0 (nodata) of red at (1, 1) in scene 1."""
    rng = np.random.default_rng(0)
    coords = {"time": np.arange(n_time), "y": 2540805.0 - 10 * np.arange(size), "x": 672075.0 + 10 * np.arange(size)}
    data = {b: (("time", "y", "x"), rng.integers(1100, 4000, (n_time, size, size)).astype("uint16")) for b in BANDS}
    scl = np.full((n_time, size, size), 4, "uint8")
    scl[0, 0, 0] = 9  # cloud
    data["red"][1][1, 1, 1] = 0
    data["scl"] = (("time", "y", "x"), scl)
    return xr.Dataset(data, coords=coords)


def write_estimate(folder, asset_mb, ids=ITEM_IDS, over_cap=False):
    fc = load_fetch()
    aoi = yaml.safe_load(open(fc.ROOT / "configs" / "aois.yaml"))["aois"]["hasdeo_large"]
    est = {
        "aoi": "hasdeo_large",
        "season": "dj2025",
        "aoi_settings": fc.s2_items.download_settings(aoi),
        "cap_mb": fc.bytecount.CAP_MB,
        "items": [{"id": i} for i in ids],
        "asset_mb": {a: asset_mb for a in ["scl"] + BANDS},
        "total_mb": 7 * asset_mb,
        "over_cap": over_cap,
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "estimate.json").write_text(json.dumps(est))
    write_gate(folder, "ITEMS_OK")


def write_gate(folder, status):
    """gate.json and its record as the quality gate's item check writes them."""
    from defmon import annual

    (folder / "gate.json").write_text(json.dumps({"status": status}))
    annual.write_record(
        folder / "gate_stage.json", {"estimate.json": folder / "estimate.json"}, {}, [folder / "gate.json"]
    )


@pytest.fixture
def fetch(monkeypatch, tmp_path, no_network):
    """The fetch script with STAC search, odc loading and the byte counter replaced by fakes."""
    monkeypatch.setenv("WORK_DIR", str(tmp_path))
    fc = load_fetch()
    counter = SimpleNamespace(bytes=0, requests=0)
    calls = {"search": 0}

    def search(aoi, dates):
        calls["search"] += 1
        return [fake_item(i) for i in ITEM_IDS]

    monkeypatch.setattr(fc.s2_items, "full_cover_items", search)
    monkeypatch.setattr(fc.bytecount, "start", lambda: counter)
    monkeypatch.setattr(fc, "configure_rio", lambda **kw: None)
    monkeypatch.setattr(fc, "load", lambda items, **kw: fake_scenes())
    return SimpleNamespace(module=fc, counter=counter, calls=calls, folder=tmp_path / "hasdeo_large" / "2025")


def test_missing_estimate_stops_before_any_request(fetch):
    with pytest.raises(SystemExit, match="estimate.json not found"):
        fetch.module.main("hasdeo_large", "dj2025", preview=False)
    assert fetch.calls["search"] == 0


def test_estimate_over_cap_or_for_another_season_stops(fetch):
    write_estimate(fetch.folder, 100.0, over_cap=True)
    with pytest.raises(SystemExit, match="above the cap"):
        fetch.module.main("hasdeo_large", "dj2025", preview=False)
    write_estimate(fetch.folder, 300.0)  # 7 x 300 MB = 2100 MB, above 1300 even without the flag
    with pytest.raises(SystemExit, match="above the cap"):
        fetch.module.main("hasdeo_large", "dj2025", preview=False)
    write_estimate(fetch.folder, 1.0)
    est = json.loads((fetch.folder / "estimate.json").read_text())
    est["season"] = "dj2026"
    (fetch.folder / "estimate.json").write_text(json.dumps(est))
    with pytest.raises(SystemExit, match="not hasdeo_large dj2025"):
        fetch.module.main("hasdeo_large", "dj2025", preview=False)
    est["season"] = "dj2025"
    est["aoi_settings"]["grid"]["width"] += 1  # the grid in aois.yaml changed after the estimate
    (fetch.folder / "estimate.json").write_text(json.dumps(est))
    with pytest.raises(SystemExit, match="other AOI settings"):
        fetch.module.main("hasdeo_large", "dj2025", preview=False)
    assert fetch.calls["search"] == 0


def test_no_download_without_a_passed_item_check(fetch):
    write_estimate(fetch.folder, 1.0)
    write_gate(fetch.folder, "INSUFFICIENT_DATA")
    with pytest.raises(SystemExit, match="item check did not pass"):
        fetch.module.main("hasdeo_large", "dj2025", preview=False)
    write_gate(fetch.folder, "ITEMS_OK")
    est = json.loads((fetch.folder / "estimate.json").read_text())
    est["total_mb"] = 6.0  # an estimate changed after the item check
    (fetch.folder / "estimate.json").write_text(json.dumps(est))
    with pytest.raises(SystemExit, match="item check did not pass"):
        fetch.module.main("hasdeo_large", "dj2025", preview=False)
    (fetch.folder / "gate.json").unlink()
    with pytest.raises(SystemExit, match="no item check"):
        fetch.module.main("hasdeo_large", "dj2025", preview=False)
    assert fetch.calls["search"] == 0


def test_other_items_than_estimated_stop(fetch):
    write_estimate(fetch.folder, 1.0, ids=ITEM_IDS[:1])
    with pytest.raises(SystemExit, match="differ from estimate.json"):
        fetch.module.main("hasdeo_large", "dj2025", preview=False)


def test_byte_stop_fires(fetch):
    write_estimate(fetch.folder, 0.01)  # far below what the counter reports
    fetch.counter.bytes = 500_000_000
    with pytest.raises(SystemExit, match="more than 125% of the estimate"):
        fetch.module.main("hasdeo_large", "dj2025", preview=False)
    assert not (fetch.folder / "hasdeo_large_dj2025_composite.tif").exists()


def test_byte_limit_edges():
    from defmon import bytecount

    assert not bytecount.over_limit(int(1.25 * 100e6 + 20e6), 100)  # exactly at the limit: still allowed
    assert bytecount.over_limit(int(1.25 * 100e6 + 20e6) + 1, 100)


def test_composite_and_count(fetch):
    write_estimate(fetch.folder, 50.0)
    fetch.counter.bytes = 1_000_000
    fetch.module.main("hasdeo_large", "dj2025", preview=False)
    with rasterio.open(fetch.folder / "hasdeo_large_dj2025_composite.tif") as src:
        comp = src.read()
        assert list(src.descriptions) == BANDS and src.tags(ns="IMAGE_STRUCTURE")["LAYOUT"] == "COG"
    with rasterio.open(fetch.folder / "hasdeo_large_dj2025_valid_count.tif") as src:
        count = src.read(1)
        assert src.tags(ns="IMAGE_STRUCTURE")["LAYOUT"] == "COG"
    ds = fake_scenes()
    for i, b in enumerate(BANDS):  # median of the valid scenes, scaled
        dn = ds[b].values.astype("float32")
        ok = (ds.scl.values == 4) & (dn != 0)
        expected = np.nanmedian(np.where(ok, dn * 0.0001 - 0.1, np.nan), axis=0)
        assert np.allclose(comp[i], expected, atol=1e-6)
    expected_count = np.full((8, 8), 3)
    expected_count[0, 0] = 2  # cloudy in scene 0
    expected_count[1, 1] = 2  # red is nodata in scene 1, so that scene does not count for any band
    assert (count == expected_count).all()
    assert not (fetch.folder / "preview").exists()


def test_scale_offset_missing_or_different_stops():
    fc = load_fetch()
    items = [fake_item(i) for i in ITEM_IDS]
    assert fc.scale_offsets(items)["red"] == (0.0001, -0.1)
    items[1].assets["red"] = SimpleNamespace(extra_fields={"raster:bands": [{"scale": 0.0001, "offset": 0.0}]})
    with pytest.raises(ValueError, match="different scale/offset for red"):
        fc.scale_offsets(items)
    items[1].assets["red"] = SimpleNamespace(extra_fields={"raster:bands": [{"scale": 0.0001}]})
    with pytest.raises(ValueError, match="no scale/offset for red"):
        fc.scale_offsets(items)
    items[1].assets["red"] = SimpleNamespace(extra_fields={})
    with pytest.raises(ValueError, match="no scale/offset for red"):
        fc.scale_offsets(items)


def test_rerun_skips_the_download(fetch, monkeypatch):
    write_estimate(fetch.folder, 50.0)
    fetch.module.main("hasdeo_large", "dj2025", preview=False)
    monkeypatch.setattr(fetch.module, "load", lambda items, **kw: pytest.fail("downloaded again"))
    fetch.module.main("hasdeo_large", "dj2025", preview=False)
    assert fetch.calls["search"] == 1
