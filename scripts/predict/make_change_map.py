"""Make the forest-loss map t1 -> t2 from the out-of-fold probabilities.

Rule: P(t1) >= 0.75 and P(t2) <= 0.25, then a 3 x 3 opening, then patches >= 1 ha. Also writes the sampling strata.
Areas go to a JSON and are not printed, so the change area stays unseen until the points are labelled.
"""

import json

import numpy as np
import rasterio
from scipy.ndimage import binary_opening, label

from defmon.paths import ROOT

AOI = "hasdeo_large"
P_T1, P_T2 = 0.75, 0.25  # candidate thresholds
MIN_PX = 100  # 1 ha at 10 m
MIN_PX_SENS = 50  # 0.5 ha, sensitivity map only
EIGHT = np.ones((3, 3), bool)  # 3 x 3 square: the opening and the 8-connected patches

OOF = ROOT / "outputs" / "oof"
OUT = ROOT / "outputs" / "change"
OUT.mkdir(exist_ok=True)


def read(name):
    with rasterio.open(OOF / f"{name}.tif") as src:
        return src.read(1), src.profile


def loss_map(cand, min_px):
    # 3 x 3 opening (outside the grid counts as not candidate), then drop 8-connected patches smaller than min_px
    opened = binary_opening(cand, structure=EIGHT, border_value=0)
    patches, _ = label(opened, structure=EIGHT)
    sizes = np.bincount(patches.ravel())
    keep = sizes >= min_px
    keep[0] = False  # label 0 = background
    return keep[patches], int(keep.sum())


def write(name, a, profile):
    prof = profile.copy()
    prof.update(dtype="uint8", nodata=None, count=1, compress="deflate")
    path = OUT / f"{AOI}_{name}.tif"
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(a.astype("uint8"), 1)
    print(f"saved {path.relative_to(ROOT)}")


counts = {"rule": f"P(t1) >= {P_T1} and P(t2) <= {P_T2}, 3x3 opening, 8-connected patches >= {MIN_PX} px"}

# U-Net (primary): change map, 0.5 ha sensitivity map and the 4 sampling strata
u1, profile = read("unet_cv_t1_prob")
u2, _ = read("unet_cv_t2_prob")
cand = (u1 >= P_T1) & (u2 <= P_T2)
change, n_patches = loss_map(cand, MIN_PX)
change_05, n_patches_05 = loss_map(cand, MIN_PX_SENS)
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
lgbm_change, n = loss_map((l1 >= P_T1) & (l2 <= P_T2), MIN_PX)
write("lgbm_change", lgbm_change, profile)
counts["lgbm"] = {"px": int(lgbm_change.sum()), "patches": n}

# NDVI (secondary): classes 1 / 0, NaN = no data at that date = never change (NaN comparisons are False)
n1, _ = read("ndvi_cv_t1_pred")
n2, _ = read("ndvi_cv_t2_pred")
ndvi_change, n = loss_map((n1 == 1) & (n2 == 0), MIN_PX)
write("ndvi_change", ndvi_change, profile)
counts["ndvi"] = {"px": int(ndvi_change.sum()), "patches": n}

out = ROOT / "data" / f"{AOI}_change_counts.json"
out.write_text(json.dumps(counts, indent=1) + "\n")
print(f"saved {out.relative_to(ROOT)} (counts not printed, blind until labelling)")
