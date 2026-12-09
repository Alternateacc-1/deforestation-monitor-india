"""train_stats_v2.json: band and index distribution of the Hasdeo training composites, the baseline for drift checks.

Usage: python scripts/train/make_train_stats.py <out.json>
Pixels: every pixel of the t1 and t2 composites that is valid in all 6 bands, pooled. Per band and index: 1 / 50 / 99%
quantiles, mean, std and 10 PSI bins (the 9 deciles inside, -inf / +inf outside). Written as strict JSON: the outer
edges are stated as text, since JSON has no infinity.
"""

import json
import sys
from pathlib import Path

import numpy as np

from defmon import predict as P
from defmon.paths import ROOT

FILES = {s: f"hasdeo_large_{s}_composite.tif" for s in ["t1", "t2"]}
DECILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def describe(values):
    """Stats of a 1-D array of finite values (numpy's default "linear" quantiles, population std)."""
    q = np.quantile(values, [0.01, 0.5, 0.99] + DECILES)
    inner = [float(v) for v in q[3:]]
    if not all(a < b for a, b in zip(inner, inner[1:])):
        raise SystemExit(f"PSI edges not strictly increasing: {inner}")
    return {
        "n": int(values.size),
        "q01": float(q[0]),
        "q50": float(q[1]),
        "q99": float(q[2]),
        "mean": float(values.mean(dtype="float64")),
        "std": float(values.std(dtype="float64")),
        "psi_inner_edges": inner,
        "psi_outer_edges": "-inf / +inf",
    }


def build(root):
    pixels, band_parts, index_parts = {}, [], []
    for season, name in FILES.items():
        bands = P.load_composite(Path(root) / "data" / name)
        valid = ~np.isnan(bands).any(axis=0)
        pixels[season] = {"total": int(valid.size), "nan_in_any_band": int((~valid).sum()), "used": int(valid.sum())}
        band_parts.append(bands[:, valid])
        index_parts.append(P.index_bands(bands[:, valid]))  # float32, as LightGBM gets them
        del bands
    band_px = np.concatenate(band_parts, axis=1)
    index_px = np.concatenate(index_parts, axis=1)
    del band_parts, index_parts
    stats = {
        "release": "models-v2",
        "files": list(FILES.values()),
        "pixels": pixels,
        "bands": {b: describe(band_px[i]) for i, b in enumerate(P.FILE_BANDS)},
        "indices": {},
    }
    for i, (name, formula) in enumerate(P.INDEX_FORMULAS.items()):
        finite = np.isfinite(index_px[i])
        stats["indices"][name] = {
            "formula": formula,
            "not_finite": int((~finite).sum()),
            **describe(index_px[i][finite]),
        }
    return stats


def to_json(stats):
    return json.dumps(stats, indent=1, allow_nan=False) + "\n"  # allow_nan=False: stop rather than write NaN


if __name__ == "__main__":
    out = Path(sys.argv[1])
    stats = build(ROOT)
    out.write_text(to_json(stats), newline="\n")  # LF on Windows too, same bytes everywhere
    print(f"saved {out}")
