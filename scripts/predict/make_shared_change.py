"""Shared layer of a yearly Hasdeo run: the pixels where the U-Net and the LightGBM 1 ha change maps both show change.

Usage: python scripts/predict/make_shared_change.py <aoi> <before> <after>      (season keys, e.g. dj2026 dj2027)
Made only for the runs defmon.annual.shared_layer() names (Hasdeo, after season Dec 2026-Jan 2027 or later); for any
other run it says so and writes nothing.
First the released LightGBM model (hash-checked) predicts the parity fixture windows, in every run, and the run stops
unless every pixel is within 1e-6 of the released values (docs/PREREGISTRATION.md). Then it predicts both composites
and makes a LightGBM 1 ha change map with the U-Net map's rule and valid mask. The shared map is 1 where both maps
are 1, 0 where the pixel is valid and not both, 255 where a composite has no valid data; it is not filtered again, so
pieces below 1 ha can stay. Writes <aoi>_<before>_<after>_shared_change.tif (released), ..._lgbm_change.tif (stays
in the work folder, never released) and shared.json (pixels and ha). The LightGBM scores are never written. The log
shows file names and sha256 only.
"""

import json
import sys

import lightgbm
import numpy as np
import rasterio

from defmon import annual
from defmon import change as C
from defmon import predict as P

LGBM = "lgbm_all_v2"
FIXTURES = "parity_fixtures_v2.npz"
MAX_ABS_LGBM = 1e-6  # pre-registered LightGBM parity tolerance


def check_lgbm_parity(model_path, fixtures_path):
    """Stop unless LightGBM on the fixture windows is within 1e-6 of the released values (float64, no NaN)."""
    with np.load(fixtures_path) as z:
        inputs, released = z["inputs"], z["lgbm_all_v2_cpu"]
    here = np.stack([P.lgbm_prob(x, model_path) for x in inputs])
    ok = here.shape == released.shape
    if ok:
        diff = np.abs(here.astype("float64") - released.astype("float64"))
        ok = not np.isnan(diff).any() and diff.max() <= MAX_ABS_LGBM
    if not ok:
        raise SystemExit(f"stop: LightGBM on the parity fixtures is not within {MAX_ABS_LGBM} of the released values")


def main(aoi, before, after):
    folder = annual.work_dir(aoi, after)
    annual.check_pair(folder, aoi, before, after)
    if not annual.shared_layer(aoi, after):
        print(f"shared layer: not made for {aoi} {after}")
        return
    if json.loads((folder / "models.json").read_text())["release"] != "models-v2":
        raise SystemExit("stop: the shared layer is written down for models-v2 only")
    prefix = f"{aoi}_{before}_{after}"
    model_dir = P.model_dir()
    model = P.release_models([LGBM], model_dir, P.HASH_FILE)[LGBM]  # hash check of the stats file and the model
    P.verify_files(model_dir, [FIXTURES], P.HASH_FILE)
    comps = {s: folder / f"{aoi}_{s}_composite.tif" for s in [before, after]}
    unet_path = folder / f"{prefix}_change.tif"
    inputs = {
        **{p.name: p for p in comps.values()},
        unet_path.name: unet_path,
        "models.json": folder / "models.json",
        model["file"]: model["path"],
        FIXTURES: model_dir / FIXTURES,
        P.STATS_FILE: model_dir / P.STATS_FILE,
    }
    params = {
        "rule": [C.P_BEFORE, C.P_AFTER, C.MIN_PX],
        "mask": "all 6 bands valid in both",
        "parity_max_abs": MAX_ABS_LGBM,
        "lightgbm": lightgbm.__version__,
    }
    check_lgbm_parity(model["path"], model_dir / FIXTURES)  # in every run, also when the maps are up to date
    record = folder / "shared_stage.json"
    if annual.up_to_date(record, inputs, params):
        print(f"shared layer {prefix}: up to date, skipped")
        return

    valid = np.ones((1,), bool)
    probs = {}
    for s in [before, after]:  # one season at a time, to keep memory low
        bands = P.load_composite(comps[s])
        valid = valid & C.valid_pixels(bands)
        probs[s] = P.lgbm_prob(bands, model["path"])
        del bands
    with rasterio.open(unet_path) as src:
        unet = src.read(1)
    if unet.shape != valid.shape or not np.array_equal(unet == C.NODATA, ~valid):
        raise SystemExit(f"stop: the no-data area of {unet_path.name} is not the invalid pixels of the composites")
    lgbm_change, _ = C.loss_map(C.candidates(probs[before], probs[after], valid), C.MIN_PX)
    shared = lgbm_change & (unet == 1)  # no new opening or size filter: the same pixels as the "both models" stratum

    lgbm_path = folder / f"{prefix}_lgbm_change.tif"
    shared_path = folder / f"{prefix}_shared_change.tif"
    annual.write_cog(lgbm_path, C.yearly_map(lgbm_change, valid), unet_path, C.NODATA, "NEAREST")
    annual.write_cog(shared_path, C.yearly_map(shared, valid), unet_path, C.NODATA, "NEAREST")
    px = int(shared.sum())
    numbers = {"px": px, "ha": round(px * 0.01, 2), "lgbm_parity": "pass", "parity_max_abs": MAX_ABS_LGBM}
    (folder / "shared.json").write_text(json.dumps(numbers, indent=1) + "\n")
    annual.write_record(record, inputs, params, [shared_path, lgbm_path, folder / "shared.json"])
    for path in [shared_path, lgbm_path]:
        print(f"saved {path.name} sha256 {P.sha256(path)}")
    print("saved shared.json (numbers not printed)")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: make_shared_change.py <aoi> <before> <after>")
    main(*sys.argv[1:])
