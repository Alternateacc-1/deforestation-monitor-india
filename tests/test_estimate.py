"""Download estimate of estimate_download.py on local tiled GeoTIFFs standing in for the S2 assets (no network)."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from affine import Affine

REPO = Path(__file__).resolve().parents[1]
ASSETS = ["scl", "blue", "green", "red", "nir", "swir16", "swir22"]
BLOCK = 512
# a 4000 x 4000 px file at 10 m around the hasdeo_large grid (left 672070, top 2540810, 2816 px):
# the grid starts 107 px right of and 119 px below its corner
TRANSFORM = Affine(10, 0, 671000, 0, -10, 2542000)


def load_estimate():
    spec = importlib.util.spec_from_file_location("estimate_download", REPO / "scripts/data/estimate_download.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_asset(path, bands=1):
    rng = np.random.default_rng(1)
    data = rng.integers(0, 255, (bands, 4000, 4000)).astype("uint8")  # random, so blocks differ in size
    profile = {"driver": "GTiff", "height": 4000, "width": 4000, "count": bands, "dtype": "uint8"}
    profile.update(crs="EPSG:32644", transform=TRANSFORM, tiled=True, blockxsize=BLOCK, blockysize=BLOCK)
    profile.update(compress="DEFLATE", interleave="pixel")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
    return str(path)


@pytest.fixture
def estimate(tmp_path, monkeypatch, no_network):
    monkeypatch.setenv("WORK_DIR", str(tmp_path / "work"))
    ed = load_estimate()
    band = write_asset(tmp_path / "band.tif")
    visual = write_asset(tmp_path / "visual.tif", bands=3)
    props = {"datetime": "2025-12-05T05:20:00Z", "eo:cloud_cover": 12.5}
    props |= {"s2:processing_baseline": "05.11", "updated": "2025-12-06T00:00:00Z"}
    assets = {a: SimpleNamespace(href=band) for a in ASSETS} | {"visual": SimpleNamespace(href=visual)}
    items = [SimpleNamespace(id=f"item{i}", properties=props, assets=assets) for i in range(2)]
    monkeypatch.setattr(ed.s2_items, "full_cover_items", lambda aoi, dates: items)
    monkeypatch.setattr(ed.bytecount, "start", lambda: SimpleNamespace(bytes=0))  # no header bytes counted
    return SimpleNamespace(module=ed, band=band, visual=visual, out=tmp_path / "work" / "hasdeo_large" / "2026")


def blocks_mb(href, rows, cols):
    with rasterio.open(href) as src:
        return sum(src.block_size(1, i, j) for i in rows for j in cols) / 1e6


def test_estimate_counts_the_blocks_the_grid_touches(estimate):
    estimate.module.main("hasdeo_large", "dj2026")
    est = json.loads((estimate.out / "estimate.json").read_text())
    # grid rows 119..2934 and cols 107..2922 touch blocks 0..5 in both directions (6 x 512 = 3072 px)
    one = blocks_mb(estimate.band, range(6), range(6))
    assert est["asset_mb"]["scl"] == round(2 * one, 3)
    assert est["total_mb"] == pytest.approx(7 * 2 * one, abs=0.01)
    assert est["tci_mb"] == round(2 * blocks_mb(estimate.visual, range(6), range(6)), 3)  # kept out of the total
    assert [i["id"] for i in est["items"]] == ["item0", "item1"] and est["over_cap"] is False
    assert est["cap_mb"] == estimate.module.bytecount.CAP_MB and est["aoi_settings"]["s2_tile"]
    assert est["max_cloud_pct"] == 40 and est["items"][0]["cloud_cover"] == 12.5  # for the quality gate


def test_over_cap_estimate_is_written_and_stops(estimate, monkeypatch):
    monkeypatch.setattr(estimate.module.bytecount, "CAP_MB", 0.001)
    with pytest.raises(SystemExit, match="above the cap"):
        estimate.module.main("hasdeo_large", "dj2026")
    assert json.loads((estimate.out / "estimate.json").read_text())["over_cap"] is True
    with pytest.raises(SystemExit, match="above the cap"):  # the kept file still stops a re-run
        estimate.module.main("hasdeo_large", "dj2026")


def test_kept_estimate_for_other_settings_stops(estimate, monkeypatch):
    estimate.module.main("hasdeo_large", "dj2026")
    estimate.module.main("hasdeo_large", "dj2026")  # same settings: kept, skipped
    monkeypatch.setattr(estimate.module.bytecount, "CAP_MB", 2000)
    with pytest.raises(SystemExit, match="other AOI settings or another cap"):
        estimate.module.main("hasdeo_large", "dj2026")


def test_aoi_with_only_a_bbox(estimate):
    crs, bounds = estimate.module.grid_bounds({"bbox": [82.675, 22.709, 82.954, 22.967]})
    assert crs == "EPSG:32644" and bounds[0] < 672070 < bounds[2] and bounds[1] < 2540810 - 28160 < bounds[3]
