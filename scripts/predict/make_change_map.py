"""Make the forest-loss map t1 -> t2 from the out-of-fold probabilities.

Rule: P(t1) >= 0.75 and P(t2) <= 0.25, then a 3 x 3 opening, then patches >= 1 ha. Also writes the sampling strata.
Areas go to a JSON and are not printed, so the change area stays unseen until the points are labelled.
The rule itself is in src/defmon/change.py, shared with the yearly run.

Usage: python scripts/predict/make_change_map.py [--out FOLDER]
By default the maps go to outputs/change/ and the counts to data/; with --out all of them go to FOLDER, so the maps
can be rebuilt without writing over the published ones.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio

from defmon import change as C
from defmon.paths import ROOT

AOI = "hasdeo_large"
P_T1, P_T2 = C.P_BEFORE, C.P_AFTER  # candidate thresholds
MIN_PX, MIN_PX_SENS = C.MIN_PX, C.MIN_PX_SENS  # 1 ha, and 0.5 ha for the sensitivity map

parser = argparse.ArgumentParser(description="Phase 1 change maps and strata", allow_abbrev=False)
parser.add_argument("--out", type=Path, help="one folder for all outputs, instead of outputs/change and data")
args = parser.parse_args()

OOF = ROOT / "outputs" / "oof"
OUT = args.out or ROOT / "outputs" / "change"
COUNTS = (args.out or ROOT / "data") / f"{AOI}_change_counts.json"
OUT.mkdir(parents=True, exist_ok=True)


def read(name):
    with rasterio.open(OOF / f"{name}.tif") as src:
        return src.read(1), src.profile


def write(name, a, profile):
    prof = profile.copy()
    prof.update(dtype="uint8", nodata=None, count=1, compress="deflate")
    path = OUT / f"{AOI}_{name}.tif"
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(a.astype("uint8"), 1)
    print(f"saved {path}")


counts = {"rule": f"P(t1) >= {P_T1} and P(t2) <= {P_T2}, 3x3 opening, 8-connected patches >= {MIN_PX} px"}

# U-Net (primary): change map, 0.5 ha sensitivity map and the 4 sampling strata
u1, profile = read("unet_cv_t1_prob")
u2, _ = read("unet_cv_t2_prob")
cand = C.candidates(u1, u2)  # Phase 1: no mask for pixels without valid data
change, n_patches = C.loss_map(cand, MIN_PX)
change_05, n_patches_05 = C.loss_map(cand, MIN_PX_SENS)
write("unet_change", change, profile)
write("unet_change_05ha", change_05, profile)
counts["unet"] = {"px": int(change.sum()), "patches": n_patches}
counts["unet_05ha"] = {"px": int(change_05.sum()), "patches": n_patches_05}

strata = np.full(u1.shape, 4, "uint8")  # 4 = other
strata[(u1 > 0.5) & (u2 <= 0.5)] = 3  # possible loss (change pixels are overwritten below)
strata[(u1 > 0.5) & (u2 > 0.5)] = 2  # stable forest
strata[change] = 1  # change (a subset of P(t1) >= 0.75 and P(t2) <= 0.25, so never stable forest)
write("strata", strata, profile)
counts["strata_px"] = {str(h): int((strata == h).sum()) for h in [1, 2, 3, 4]}

# LightGBM (secondary): same rule on its probabilities
l1, _ = read("lgbm_cv_t1_prob")
l2, _ = read("lgbm_cv_t2_prob")
lgbm_change, n = C.loss_map(C.candidates(l1, l2), MIN_PX)
write("lgbm_change", lgbm_change, profile)
counts["lgbm"] = {"px": int(lgbm_change.sum()), "patches": n}

# NDVI (secondary): classes 1 / 0, NaN = no data at that date = never change (NaN comparisons are False)
n1, _ = read("ndvi_cv_t1_pred")
n2, _ = read("ndvi_cv_t2_pred")
ndvi_change, n = C.loss_map((n1 == 1) & (n2 == 0), MIN_PX)
write("ndvi_change", ndvi_change, profile)
counts["ndvi"] = {"px": int(ndvi_change.sum()), "patches": n}

COUNTS.write_text(json.dumps(counts, indent=1) + "\n")
print(f"saved {COUNTS} (counts not printed, blind until labelling)")
