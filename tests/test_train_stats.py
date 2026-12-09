"""Training statistics: which pixels are used, what is counted, and the PSI edges."""

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_train_stats", REPO / "scripts" / "train" / "make_train_stats.py")
make_train_stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_train_stats)


def write_composite(path, bands):
    profile = {"driver": "GTiff", "width": bands.shape[2], "height": bands.shape[1], "count": 6, "dtype": "float32"}
    with rasterio.open(path, "w", crs="EPSG:32644", transform=from_origin(0, 0, 10, 10), **profile) as dst:
        dst.write(bands)
        dst.descriptions = ("blue", "green", "red", "nir", "swir16", "swir22")


def test_pixels_counts_and_edges(tmp_path):
    rng = np.random.default_rng(0)
    (tmp_path / "data").mkdir()
    t1 = rng.uniform(0.01, 0.4, (6, 40, 50)).astype("float32")
    t1[0, 0, 0] = np.nan  # NaN in one band only: the whole pixel is left out
    t1[:, 1, :5] = np.nan
    t1[2, 3, 3], t1[3, 3, 3] = -0.1, 0.1  # red + nir = 0: NDVI not finite on a valid pixel
    t2 = rng.uniform(0.01, 0.4, (6, 40, 50)).astype("float32")
    write_composite(tmp_path / "data" / "hasdeo_large_t1_composite.tif", t1)
    write_composite(tmp_path / "data" / "hasdeo_large_t2_composite.tif", t2)

    stats = make_train_stats.build(tmp_path)
    assert stats["pixels"]["t1"] == {"total": 2000, "nan_in_any_band": 6, "used": 1994}
    assert stats["pixels"]["t2"] == {"total": 2000, "nan_in_any_band": 0, "used": 2000}
    blue = stats["bands"]["blue"]
    pooled = np.concatenate([t1[0][~np.isnan(t1).any(axis=0)], t2[0].ravel()])
    assert blue["n"] == 3994
    assert blue["mean"] == pytest.approx(pooled.mean(dtype="float64"))
    assert blue["q50"] == pytest.approx(float(np.quantile(pooled, 0.5)))
    assert blue["psi_inner_edges"] == pytest.approx(list(np.quantile(pooled, np.arange(1, 10) / 10)))
    assert blue["psi_outer_edges"] == "-inf / +inf"
    assert stats["indices"]["ndvi"]["not_finite"] == 1 and stats["indices"]["ndvi"]["n"] == 3993
    assert stats["indices"]["nbr"]["not_finite"] == 0

    # strict JSON: no NaN / Infinity tokens, and a parser that rejects them reads it back unchanged
    text = make_train_stats.to_json(stats)
    assert not re.search(r"NaN|Infinity", text)

    def no_constants(token):
        raise ValueError(f"non-standard JSON token {token}")

    assert json.loads(text, parse_constant=no_constants) == stats


def test_nan_is_not_written():
    with pytest.raises(ValueError):
        make_train_stats.to_json({"mean": float("nan")})


def test_tied_edges_stop():
    with pytest.raises(SystemExit, match="not strictly increasing"):
        make_train_stats.describe(np.zeros(100, "float32"))
