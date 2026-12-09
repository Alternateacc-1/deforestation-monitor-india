"""Polygons and before / after image chips of the change patches of a yearly run.

Usage: python scripts/predict/make_patches.py <aoi> <before> <after>
Patches are the 8-connected patches of the 1 ha change map, numbered in raster-scan order of their first pixel
(top row first, then left column): ids <aoi>-<year>-0001, ... Each patch becomes one Polygon or MultiPolygon (pixels
that touch only at a corner are separate parts) in EPSG:4326, coordinates rounded to 7 decimals; its area is its
pixel count x 0.01 ha (10 m pixels of the UTM grid). Chips: a square around each patch (side = the longer box side
+ 10 px on each side, at least 64 px, moved inside the grid), red / green / blue of each composite, reflectance
0-0.3 stretched to 0-255, no data black, the patch edge in yellow. Writes <aoi>_<before>_<after>_patches.geojson
and chips/. Nothing about the patches is printed.
"""

import json
import sys

import numpy as np
import rasterio
from PIL import Image
from rasterio.features import shapes
from rasterio.warp import transform_geom
from scipy.ndimage import binary_erosion, find_objects, label
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

from defmon import annual, seasons
from defmon.change import EIGHT
from defmon.predict import load_composite

MARGIN, MIN_SIDE = 10, 64  # chip margin and smallest chip side, in pixels
STRETCH = 0.3  # reflectance shown as full brightness
YELLOW = (255, 255, 0)


def number_patches(change):
    """Label array of the change pixels (value 1), patches numbered 1..n in raster-scan order of their first pixel."""
    lab, n = label(change == 1, structure=EIGHT)
    if n == 0:
        return lab, 0
    values, first = np.unique(lab.ravel(), return_index=True)
    order = values[1:][np.argsort(first[1:])]  # skip 0 = background
    renumber = np.zeros(n + 1, lab.dtype)
    renumber[order] = np.arange(1, n + 1)
    return renumber[lab], n


def round_coords(c, digits=7):
    if isinstance(c, (list, tuple)):
        return [round_coords(x, digits) for x in c]
    return round(c, digits)


def polygons(lab, n, transform, crs):
    """One GeoJSON geometry in EPSG:4326 per patch (index 0 = patch 1)."""
    parts = [[] for _ in range(n)]
    # 4-connected pieces of each label: valid rings; corner-touching pieces of a patch become a MultiPolygon
    for geom, value in shapes(lab.astype("int32"), mask=lab > 0, connectivity=4, transform=transform):
        parts[int(value) - 1].append(shape(geom))
    out = []
    for pieces in parts:
        geom = transform_geom(crs, "EPSG:4326", mapping(unary_union(pieces)))
        out.append({"type": geom["type"], "coordinates": round_coords(geom["coordinates"])})
    return out


def chip_side(box):
    """Side of the square chip of a patch whose box is `box` (row slice, column slice)."""
    longest = max(box[0].stop - box[0].start, box[1].stop - box[1].start)
    return max(longest + 2 * MARGIN, MIN_SIDE)


def chip_window(sl, side, size):
    """Start and length of the chip along one axis: `side` px centred on slice `sl`, kept inside a grid `size` px
    long (cut to the grid when the grid is shorter)."""
    side = min(side, size)
    centre = (sl.start + sl.stop) / 2
    start = int(round(centre - side / 2))
    return min(max(start, 0), size - side), side


def chip_rgb(bands, rows, cols, patch):
    """uint8 RGB chip of a composite window, with the patch edge in yellow."""
    rgb = bands[[2, 1, 0], rows, cols]  # red, green, blue of the file-order bands
    img = np.nan_to_num(np.clip(rgb / STRETCH, 0, 1), nan=0)
    img = np.round(img * 255).astype("uint8").transpose(1, 2, 0)
    edge = patch & ~binary_erosion(patch, border_value=0)
    img[edge] = YELLOW
    return img


def main(aoi, before, after):
    folder = annual.work_dir(aoi, after)
    annual.check_pair(folder, aoi, before, after)
    prefix = f"{aoi}_{before}_{after}"
    year = seasons.year(after)
    change_path = folder / f"{prefix}_change.tif"
    inputs = {change_path.name: change_path}
    for s in [before, after]:
        for kind in ["composite", "forest_prob"]:
            inputs[f"{aoi}_{s}_{kind}.tif"] = folder / f"{aoi}_{s}_{kind}.tif"
    params = {"margin": MARGIN, "min_side": MIN_SIDE, "stretch": STRETCH, "digits": 7}
    record = folder / "patches_stage.json"
    if annual.up_to_date(record, inputs, params):
        print(f"patches {prefix}: up to date, skipped")
        return

    with rasterio.open(change_path) as src:
        change, transform, crs = src.read(1), src.transform, src.crs
    lab, n = number_patches(change)
    geoms = polygons(lab, n, transform, crs)
    comps = {s: load_composite(folder / f"{aoi}_{s}_composite.tif") for s in [before, after]}
    probs = {}
    for s in [before, after]:
        with rasterio.open(folder / f"{aoi}_{s}_forest_prob.tif") as src:
            probs[s] = src.read(1)

    chips = folder / "chips"
    if chips.exists():  # a redo starts from an empty folder, so no old chip is left behind
        for old in chips.glob("*.png"):
            old.unlink()
    chips.mkdir(exist_ok=True)
    features, outputs = [], []
    H, W = change.shape
    for k, sl in enumerate(find_objects(lab), start=1):
        pid = f"{aoi}-{year}-{k:04d}"
        side = chip_side(sl)
        r0, h = chip_window(sl[0], side, H)
        c0, w = chip_window(sl[1], side, W)
        rows, cols = slice(r0, r0 + h), slice(c0, c0 + w)
        patch = lab[rows, cols] == k
        names = {}
        for s in [before, after]:
            path = chips / f"{pid}_{s}.png"
            Image.fromarray(chip_rgb(comps[s], rows, cols, patch)).save(path)
            names[s] = path.name
            outputs.append(path)
        pixels = lab[sl] == k  # inside the patch's box only, faster than the whole grid
        n_px = int(pixels.sum())
        props = {
            "id": pid,
            "aoi": aoi,
            "before": before,
            "after": after,
            "n_px": n_px,
            "area_ha": round(n_px * 0.01, 2),
            "score_before_mean": round(float(probs[before][sl][pixels].mean()), 4),  # uncalibrated U-Net score
            "score_after_mean": round(float(probs[after][sl][pixels].mean()), 4),
            "chip_before": names[before],
            "chip_after": names[after],
        }
        features.append({"type": "Feature", "id": pid, "properties": props, "geometry": geoms[k - 1]})

    out = folder / f"{prefix}_patches.geojson"
    out.write_text(json.dumps({"type": "FeatureCollection", "features": features}, separators=(",", ":")) + "\n")
    annual.write_record(record, inputs, params, [out, *outputs])
    print(f"saved {out.name} and the chips in {chips} (nothing about the patches printed)")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: make_patches.py <aoi> <before> <after>")
    main(*sys.argv[1:])
