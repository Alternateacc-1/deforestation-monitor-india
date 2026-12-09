"""Compare the change maps with Hansen GFC loss, descriptively (no pass / fail).

Measures "within 30 m" agreement both ways and patch matching. Hansen maps loss of any tree cover, so it is a
comparison, not a ground truth.
"""

import json
import sys

import numpy as np
import pandas as pd
import rasterio

from defmon.hansen import DISK, PX_HA, hansen_mask, measures, near, patch_match, share
from defmon.paths import ROOT

MIN_PX = 100  # Hansen patches >= 1 ha

MAPS = {"unet": "U-Net 1 ha (main)", "unet_05ha": "U-Net 0.5 ha", "lgbm": "LightGBM", "ndvi": "NDVI"}
FILES = {"unet": "unet_change", "unet_05ha": "unet_change_05ha", "lgbm": "lgbm_change", "ndvi": "ndvi_change"}
WINDOWS = {
    "2023-24": [23, 24],
    "2022-25": [22, 23, 24, 25],
    "2023": [23],
    "2024": [24],
    "2025": [25],
}  # lossyear code = year - 2000
MAIN = ("2023-24", True)  # (window, treecover2000 >= 10%)
ROWS_UNET = [(w, tc) for w in WINDOWS for tc in (True, False)]
ROWS_OTHER = [("2023-24", True), ("2022-25", True)]
ROWS_H2 = [(w, tc) for w in ("2023-24", "2022-25") for tc in (True, False)]
STRATA = {1: "change", 2: "stable forest", 3: "possible loss", 4: "other"}


def read(path, grid=None):
    with rasterio.open(path) as src:
        assert src.res == (10.0, 10.0), f"{path.name}: the 3 px disk assumes 10 m pixels"
        if grid is not None:  # every raster must be on the same grid
            assert (src.crs, src.transform, src.shape) == grid, f"{path.name} is not on the change-map grid"
        return src.read(1), (src.crs, src.transform, src.shape)


def tc_name(tc10):
    return "tc>=10" if tc10 else "all"


def main():
    aoi = sys.argv[1]
    strata, grid = read(ROOT / "outputs" / "change" / f"{aoi}_strata.tif")
    assert set(np.unique(strata)) <= set(STRATA), "strata should be 1-4"
    lossyear, _ = read(ROOT / "data" / f"{aoi}_hansen_lossyear.tif", grid)
    treecover, _ = read(ROOT / "data" / f"{aoi}_hansen_treecover2000.tif", grid)
    assert (lossyear != 255).all() and (treecover != 255).all(), "Hansen has nodata (255) inside the grid"
    with open(ROOT / "data" / f"{aoi}_change_counts.json") as f:
        counts = json.load(f)

    maps = {}
    for m in MAPS:
        a, _ = read(ROOT / "outputs" / "change" / f"{aoi}_{FILES[m]}.tif", grid)
        assert set(np.unique(a)) <= {0, 1}, f"{m}: change map should be 0 / 1"
        maps[m] = a == 1
        n_patch = patch_match(maps[m], maps[m], 1)[0]
        assert maps[m].sum() == counts[m]["px"] and n_patch == counts[m]["patches"], f"{m}: differs from counts json"
    assert (maps["unet"] == (strata == 1)).all(), "U-Net change map should equal stratum 1"

    print(f"{aoi}: Hansen comparison (descriptive only; Hansen = loss of any tree cover, not FSI forest, not a truth)")
    print(f"grid {grid[2][0]} x {grid[2][1]} px; within 30 m = disk of {DISK.sum()} px; Hansen patches >= {MIN_PX} px")
    print(
        "(a) / (b) are agreement shares with Hansen within 30 m, NOT user's / producer's accuracy; the 30 m "
        "tolerance raises agreement, so they are not comparable with the user's accuracy from the change points."
    )
    print(f"\n2022 (lossyear code 22): {int((lossyear == 22).sum())} Hansen loss px in the grid, so no 2022 row")
    print("Hansen loss per mask (ha):")
    for w, tc in ROWS_UNET:
        print(f"  {w:<8} {tc_name(tc):<7} {hansen_mask(lossyear, treecover, WINDOWS[w], tc).sum() * PX_HA:>9.1f} ha")

    for m, name in MAPS.items():
        a = maps[m]
        print(f"\n{name}: mapped {a.sum() * PX_HA:.1f} ha in {counts[m]['patches']} patches")
        rows = []
        for w, tc in ROWS_UNET if m == "unet" else ROWS_OTHER:
            h = hansen_mask(lossyear, treecover, WINDOWS[w], tc)
            a_k, a_n, b_k, b_n = measures(a, h)
            mp, mp_px, mh, mh_px = patch_match(a, near(h), 1)
            hp, hp_px, hh, hh_px = patch_match(h, near(a), MIN_PX)
            row = {
                "window": w,
                "tree cover": tc_name(tc),
                "(a) map px near Hansen": share(a_k, a_n),
                "(b) Hansen px near map": share(b_k, b_n),
                "map patches matched": f"{mh} / {mp} ({mh_px * PX_HA:.1f} / {mp_px * PX_HA:.1f} ha)",
                "Hansen patches >= 1 ha matched": f"{hh} / {hp} ({hh_px * PX_HA:.1f} / {hp_px * PX_HA:.1f} ha)",
            }
            if m in ("lgbm", "ndvi"):  # (a) split by U-Net stratum 1
                for part, sel in (("inside", strata == 1), ("outside", strata != 1)):
                    row[f"(a) {part} U-Net stratum 1"] = share(*measures(a & sel, h)[:2])
            rows.append(row)
        print(pd.DataFrame(rows).to_string(index=False))

    # prediction set before the run: U-Net-only (a) lower than shared (a), main mask only
    h = hansen_mask(lossyear, treecover, WINDOWS[MAIN[0]], MAIN[1])
    only = share(*measures(maps["unet"] & ~maps["lgbm"], h)[:2])
    shared = share(*measures(maps["unet"] & maps["lgbm"], h)[:2])
    print(f"\nPrediction check, Hansen {MAIN[0]} {tc_name(MAIN[1])}, measure (a):")
    print(f"  U-Net-only (not LightGBM change): {only}")
    print(f"  shared with LightGBM:             {shared}")
    print(
        "  predicted: U-Net-only lower; equal or reversed = does not support the prediction. Confounded by patch "
        "size (U-Net-only is mostly small patches, which 30 m Hansen catches less well). Hansen cannot tell "
        "non-forest at t1 from forest at t2, so a lower U-Net-only share supports 'less Hansen loss nearby', not "
        "the cause. Not fully blind: the Hansen patch sizes, LightGBM's patches and the change-point results "
        "were seen before the prediction. Supporting and descriptive only; the direct evidence is the change "
        "reference sample (score_change_points.py)."
    )

    print(
        "\nHansen loss px with NO U-Net 1 ha change within 30 m, by U-Net stratum (ha). Descriptive only, "
        "NOT an omission estimate."
    )
    rows = []
    unet_near = near(maps["unet"])
    for w, tc in ROWS_H2:
        h = hansen_mask(lossyear, treecover, WINDOWS[w], tc)
        far = h & ~unet_near
        by_s = {s: int((far & (strata == s)).sum()) for s in STRATA}
        assert by_s[1] == 0, "a stratum-1 pixel is U-Net change, so it cannot be far from it"
        row = {
            "window": w,
            "tree cover": tc_name(tc),
            "Hansen ha": round(h.sum() * PX_HA, 1),
            "no change within 30 m ha": round(far.sum() * PX_HA, 1),
        }
        row.update({f"{STRATA[s]} ha": round(by_s[s] * PX_HA, 1) for s in (2, 3, 4)})
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))

    print(
        "\nnotes: main result = U-Net 1 ha vs Hansen 2023-24, treecover2000 >= 10%. (b) counts every Hansen loss "
        "pixel, also patches < 1 ha that a 1 ha map cannot show; this alone pulls (b) down. The "
        "treecover2000 >= 10% filter can split one Hansen patch into pieces < 1 ha. Hansen loss years are calendar "
        "years, t1 = Dec 2022 - Jan 2023 and t2 = Dec 2024 - Jan 2025, so 2023-24 is only roughly the same window "
        "(loss in Jan 2023 or Dec 2024 can fall on either side); 2025 loss is mostly after t2. Hansen pixels "
        "(~25-28 m) are nearest-resampled to 10 m, so their edges are jagged on this grid. Outside the grid counts "
        "as no loss / no change, so edge pixels can only lose matches."
    )


if __name__ == "__main__":
    main()
