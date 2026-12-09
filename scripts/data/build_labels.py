"""Forest / non-forest / ignore labels (1 / 0 / 255) from the Dynamic World trees mean and ESA WorldCover 2021.

Forest needs WorldCover tree cover too; where WorldCover says tree cover, non-forest needs DW < 0.1. Hansen is
never used here: it is kept for checking change.

--rule v1 rebuilds the first rule (no DW < 0.1 cut: WorldCover tree cover is never non-forest), saved as
*_labels_v1.tif. The label checks score against it. --out writes the files to another folder.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rioxarray
from matplotlib.colors import ListedColormap

from defmon.paths import ROOT

parser = argparse.ArgumentParser()
parser.add_argument("aoi")  # required: no default, so a bare run cannot overwrite the 10 km hasdeo files
parser.add_argument("--rule", choices=["current", "v1"], default="current")
parser.add_argument("--out", type=Path, help="folder for the label files and quick look (default data/ and outputs/)")
args = parser.parse_args()

AOI = args.aoi
FOREST_MIN = 0.6  # DW trees mean above this -> forest
NONFOREST_MAX = 0.2  # DW trees mean below this -> non-forest
NONFOREST_MAX_WC_TREE = 0.1  # stricter cut where WorldCover says tree cover (set by the label-rule check)
WC_TREE = 10  # WorldCover class 10 = tree cover
SUFFIX = "_v1" if args.rule == "v1" else ""

wc_da = rioxarray.open_rasterio(ROOT / "data" / f"{AOI}_worldcover2021.tif")
wc = wc_da.values[0]

for season in ["t1", "t2"]:
    dw_da = rioxarray.open_rasterio(ROOT / "data" / f"{AOI}_{season}_dw_trees.tif")
    # must be the same grid, otherwise the pixel-by-pixel comparison is wrong
    assert dw_da.rio.crs == wc_da.rio.crs and dw_da.rio.transform() == wc_da.rio.transform()
    assert dw_da.shape == wc_da.shape
    dw = dw_da.values[0]

    dw_forest = dw > FOREST_MIN
    dw_nonforest = dw < NONFOREST_MAX  # NaN compares False, so missing DW pixels end up as ignore
    wc_cut = NONFOREST_MAX_WC_TREE if args.rule == "current" else 0.0  # DW is never below 0, so v1 has no cut

    label = np.full(dw.shape, 255, dtype=np.uint8)
    label[dw_forest & (wc == WC_TREE)] = 1
    label[dw_nonforest & (wc != WC_TREE) & (wc != 0)] = 0  # wc 0 = WorldCover nodata
    if args.rule == "current":
        label[(dw < wc_cut) & (wc == WC_TREE)] = 0  # WorldCover is from 2021, may be cleared since

    # pixels DW was confident about but WorldCover disagreed with (DW-non-forest ones only if DW >= the cut)
    drop_forest = int(np.sum(dw_forest & (wc != WC_TREE)))
    drop_nonforest = int(np.sum(dw_nonforest & (dw >= wc_cut) & (wc == WC_TREE)))
    kept_wc_tree = int(np.sum((dw < wc_cut) & (wc == WC_TREE)))

    out = dw_da.copy(data=label[None]).rio.write_nodata(255)
    path = (args.out or ROOT / "data") / f"{AOI}_{season}_labels{SUFFIX}.tif"
    out.rio.to_raster(path, driver="COG")

    n = label.size
    print(f"{season} ({args.rule} rule): saved {path}")
    print(
        f"  forest {100 * np.mean(label == 1):.1f}%   non-forest {100 * np.mean(label == 0):.1f}%   "
        f"ignore {100 * np.mean(label == 255):.1f}%"
    )
    removed = drop_forest + drop_nonforest
    print(f"  WorldCover filter removed {removed} px ({100 * removed / n:.1f}% of grid):")
    print(
        f"    {drop_forest} DW-forest px not tree cover in WC "
        f"({100 * drop_forest / max(dw_forest.sum(), 1):.1f}% of DW forest)"
    )
    print(
        f"    {drop_nonforest} DW-non-forest px tree cover in WC with DW >= {wc_cut} "
        f"({100 * drop_nonforest / max(dw_nonforest.sum(), 1):.1f}% of DW non-forest)"
    )
    print(f"  kept as non-forest although WC tree cover (DW < {wc_cut}): {kept_wc_tree} px")

    if season == "t2":
        # quick look: green = forest, tan = non-forest, grey = ignore
        img = np.where(label == 255, 2, label)
        cmap = ListedColormap(["#d9b26f", "#1b7837", "#bdbdbd"])
        plt.figure(figsize=(8, 8))
        plt.imshow(img, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        plt.title(f"{AOI} {season} labels ({args.rule} rule): green forest, tan non-forest, grey ignore")
        plt.axis("off")
        png = (args.out or ROOT / "outputs") / f"{AOI}_{season}_labels{SUFFIX}.png"
        plt.savefig(png, dpi=150, bbox_inches="tight")
        print(f"  saved {png}")
