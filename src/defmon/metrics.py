"""Pixel scoring shared by every model, so NDVI, LightGBM and the U-Net are scored by the same code.

Labels: 1 forest, 0 non-forest, 255 ignore; ignore pixels are never counted. Headline: per-class F1 and IoU, mean
IoU and balanced accuracy; overall accuracy is secondary.
"""

import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import distance_transform_edt

from defmon.paths import ROOT

AOI = "hasdeo_large"
SEASONS = ["t1", "t2"]
TILE = 256
WC_WATER = 80
DIST_BINS = [(0, 5), (5, 10), (10, 1000)]  # km to the nearest train pixel


def counts(pred: np.ndarray, label: np.ndarray, keep: np.ndarray | None = None) -> dict[str, int]:
    """Confusion counts, forest = positive class, on labelled pixels only (and inside keep, if given)."""
    m = label != 255
    if keep is not None:
        m = m & keep
    p = pred[m].astype(bool)
    t = label[m] == 1
    return {"tp": int((p & t).sum()), "fp": int((p & ~t).sum()), "fn": int((~p & t).sum()), "tn": int((~p & ~t).sum())}


def add(*cs: dict[str, int]) -> dict[str, int]:
    """Pool counts (e.g. seasons) by adding them."""
    return {k: sum(c[k] for c in cs) for k in ["tp", "fp", "fn", "tn"]}


def div(a: float, b: float) -> float:
    return a / b if b > 0 else float("nan")


def scores(c: dict[str, int]) -> dict[str, float]:
    """F1, IoU, recall per class, overall and balanced accuracy, mean IoU from confusion counts."""
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    s = {
        "f1_forest": div(2 * tp, 2 * tp + fp + fn),
        "iou_forest": div(tp, tp + fp + fn),
        "f1_nonforest": div(2 * tn, 2 * tn + fn + fp),
        "iou_nonforest": div(tn, tn + fn + fp),
        "recall_forest": div(tp, tp + fn),
        "recall_nonforest": div(tn, tn + fp),
        "overall_acc": div(tp + tn, tp + fp + fn + tn),
        "pixels": tp + fp + fn + tn,
        "forest_share": div(tp + fn, tp + fp + fn + tn),  # share of forest in the labels
    }
    s["miou"] = (s["iou_forest"] + s["iou_nonforest"]) / 2
    s["balanced_acc"] = (s["recall_forest"] + s["recall_nonforest"]) / 2
    return s


def load_labels() -> dict[str, np.ndarray]:
    """Label rasters of both seasons."""
    return {s: rasterio.open(ROOT / "data" / f"{AOI}_{s}_labels.tif").read(1) for s in SEASONS}


def cv_test_mask(fold: int, shape: tuple[int, int]) -> np.ndarray:
    """Pixels of the test quadrant of one CV fold (schemes "cv0" .. "cv3", see make_cv_folds.py)."""
    tiles = pd.read_csv(ROOT / "data" / f"{AOI}_cv_tiles.csv")
    m = np.zeros(shape, bool)
    for r in tiles[(tiles.fold == fold) & (tiles.role == "test")].itertuples():
        m[r.tile_row * TILE : (r.tile_row + 1) * TILE, r.tile_col * TILE : (r.tile_col + 1) * TILE] = True
    return m


def save_map(arr: np.ndarray, path) -> None:
    """Write a float32 COG on the label grid (same CRS / transform as the labels), NaN = no data."""
    import rioxarray  # only needed here

    template = rioxarray.open_rasterio(ROOT / "data" / f"{AOI}_t1_labels.tif")
    assert arr.shape == template.shape[1:]
    out = template.copy(data=arr.astype("float32")[None]).rio.write_nodata(np.nan)
    out.rio.to_raster(path, driver="COG")


def all_windows() -> list[tuple[str, int, int]]:
    """Scheme "all" (the deployed model): every 256 px window, stride 128, that is >= 20% labelled, per season.

    Same window rule as make_splits.py / make_cv_folds.py; no val, no test.
    """
    labels = load_labels()
    out = []
    for s in SEASONS:
        H, W = labels[s].shape
        for r0 in range(0, H - TILE + 1, 128):
            for c0 in range(0, W - TILE + 1, 128):
                if np.mean(labels[s][r0 : r0 + TILE, c0 : c0 + TILE] != 255) >= 0.2:
                    out.append((s, r0, c0))
    return out


def split_masks(scheme: str, shape: tuple[int, int]) -> dict[str, dict[str, np.ndarray]]:
    """Union of the kept samples of each split, per season: {season: {split: bool mask}}."""
    if scheme == "all":
        out = {s: {sp: np.zeros(shape, bool) for sp in ["train", "val", "test"]} for s in SEASONS}
        for s, r0, c0 in all_windows():
            out[s]["train"][r0 : r0 + TILE, c0 : c0 + TILE] = True
        return out
    if scheme.startswith("cv"):  # CV fold: train windows from the folds file, no val, test = the quadrant
        fold = int(scheme[2:])
        df = pd.read_csv(ROOT / "data" / f"{AOI}_cv_folds.csv")
        df = df[(df.fold == fold) & df.keep]
        out = {}
        for s in SEASONS:
            out[s] = {"train": np.zeros(shape, bool), "val": np.zeros(shape, bool), "test": cv_test_mask(fold, shape)}
            for r in df[df.season == s].itertuples():
                out[s]["train"][r.row_off : r.row_off + TILE, r.col_off : r.col_off + TILE] = True
        return out
    df = pd.read_csv(ROOT / "data" / f"{AOI}_splits.csv")
    df = df[(df.scheme == scheme) & df.keep]
    out = {}
    for s in SEASONS:
        out[s] = {sp: np.zeros(shape, bool) for sp in ["train", "val", "test"]}
        for r in df[df.season == s].itertuples():
            out[s][r.split][r.row_off : r.row_off + TILE, r.col_off : r.col_off + TILE] = True
    return out


def samples(scheme: str, split: str) -> list[tuple[str, int, int]]:
    """(season, row_off, col_off) of the kept samples of one split."""
    if scheme == "all":
        return all_windows() if split == "train" else []
    if scheme.startswith("cv"):
        fold = int(scheme[2:])
        if split == "train":
            df = pd.read_csv(ROOT / "data" / f"{AOI}_cv_folds.csv")
            df = df[(df.fold == fold) & df.keep]
            return [(r.season, r.row_off, r.col_off) for r in df.itertuples()]
        if split == "val":
            return []  # no val inside a CV fold (fixed number of steps)
        # test: stride-128 windows over the quadrant, starting 128 px outside it where possible, so every quadrant
        # pixel is covered by overlapping windows (input pixels outside the quadrant lie in the buffer, never train)
        rows, cols = np.nonzero(cv_test_mask(fold, (11 * TILE, 11 * TILE)))
        r_lo, r_hi, c_lo, c_hi = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
        r_starts = range(max(r_lo - 128, 0), min(r_hi - 128, 11 * TILE - TILE) + 1, 128)
        c_starts = range(max(c_lo - 128, 0), min(c_hi - 128, 11 * TILE - TILE) + 1, 128)
        return [(s, r0, c0) for s in SEASONS for r0 in r_starts for c0 in c_starts]
    df = pd.read_csv(ROOT / "data" / f"{AOI}_splits.csv")
    df = df[(df.scheme == scheme) & (df.split == split) & df.keep]
    return [(r.season, r.row_off, r.col_off) for r in df.itertuples()]


def val_counts(preds: dict, labels: dict, masks: dict) -> dict[str, int]:
    """Counts on the val pixels of both seasons pooled (for tuning and early stopping)."""
    return add(*[counts(preds[s], labels[s], masks[s]["val"]) for s in SEASONS])


def test_rows(preds: dict, labels: dict, masks: dict, model: str, scheme: str) -> list[dict]:
    """One row per (season or pooled, subset): all, no_water and the distance-to-train bins."""
    wc = rasterio.open(ROOT / "data" / f"{AOI}_worldcover2021.tif").read(1)
    per_season = {}
    for s in SEASONS:
        test = masks[s]["test"]
        dist_km = distance_transform_edt(~masks[s]["train"]) * 10 / 1000
        sub = {"all": test, "no_water": test & (wc != WC_WATER)}
        for lo, hi in DIST_BINS:
            sub[f"dist_{lo}_{hi if hi < 1000 else 'plus'}km"] = test & (dist_km >= lo) & (dist_km < hi)
        per_season[s] = {name: counts(preds[s], labels[s], m) for name, m in sub.items()}
    rows = []
    for season in SEASONS + ["pooled"]:
        for name in per_season["t1"]:
            c = add(*[per_season[s][name] for s in SEASONS]) if season == "pooled" else per_season[season][name]
            rows.append({"model": model, "scheme": scheme, "season": season, "subset": name, **c, **scores(c)})
    return rows


HEADLINE = ["miou", "balanced_acc", "f1_forest", "f1_nonforest", "iou_forest", "iou_nonforest", "overall_acc", "pixels"]


def flat_metrics(rows: list[dict]) -> dict[str, float]:
    """Test rows as {"test_pooled_all_miou": ...} for MLflow; empty subsets (NaN) are left out."""
    out = {}
    for r in rows:
        for k in HEADLINE:
            if not np.isnan(r[k]):
                out[f"test_{r['season']}_{r['subset']}_{k}"] = float(r[k])
    return out


def clean_json(x):
    """Replace NaN (not valid JSON) by None, recursively."""
    if isinstance(x, dict):
        return {k: clean_json(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean_json(v) for v in x]
    if isinstance(x, float) and np.isnan(x):
        return None
    return x
