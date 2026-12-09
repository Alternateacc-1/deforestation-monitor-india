"""Change map of the yearly run, from the forest probabilities of the before and after seasons.

Usage: python scripts/predict/make_yearly_change.py <aoi> <before> <after>      (season keys, e.g. dj2025 dj2026)
Reads <aoi>_<season>_forest_prob.tif and the two composites from the work folder. Same rule as the Phase 1 map
(src/defmon/change.py); a pixel without valid data in either composite is never a candidate and is 255 in the maps.
Writes <aoi>_<before>_<after>_change.tif (1 ha, the main layer) and ..._change_05ha.tif (sensitivity only).
Areas and counts go to change.json, never to the log.
"""

import json
import sys

import numpy as np
import rasterio

from defmon import annual
from defmon import change as C
from defmon.predict import load_composite


def write_change_maps(p_before_path, p_after_path, folder, prefix, valid=None):
    """Both change maps as COGs in `folder`; returns their paths and their numbers (pixels, patches, ha).

    valid=None is the Phase 1 rule (no mask); the yearly run passes the pixels valid in both composites.
    """
    with rasterio.open(p_before_path) as a, rasterio.open(p_after_path) as b:
        assert a.crs == b.crs and a.transform == b.transform and a.shape == b.shape, "grids differ"
        p_before, p_after = a.read(1), b.read(1)
    cand = C.candidates(p_before, p_after, valid)
    paths, numbers = [], {}
    for name, min_px in [("change", C.MIN_PX), ("change_05ha", C.MIN_PX_SENS)]:
        change, n_patches = C.loss_map(cand, min_px)
        out = change.astype("uint8") if valid is None else C.yearly_map(change, valid)
        path = folder / f"{prefix}_{name}.tif"
        annual.write_cog(path, out, p_before_path, C.NODATA, "NEAREST")
        paths.append(path)
        numbers[name] = {"px": int(change.sum()), "patches": n_patches, "ha": round(int(change.sum()) * 0.01, 2)}
    return paths, numbers


def main(aoi, before, after):
    folder = annual.work_dir(aoi, after)
    annual.check_pair(folder, aoi, before, after)
    prefix = f"{aoi}_{before}_{after}"
    inputs = {
        f"{aoi}_{s}_{kind}.tif": folder / f"{aoi}_{s}_{kind}.tif"
        for s in [before, after]
        for kind in ["composite", "forest_prob"]
    }
    params = {"rule": [C.P_BEFORE, C.P_AFTER, C.MIN_PX, C.MIN_PX_SENS], "mask": "all 6 bands valid in both"}
    record = folder / "change_stage.json"
    if annual.up_to_date(record, inputs, params):
        print(f"change {prefix}: up to date, skipped")
        return
    valid = np.ones((1,), bool)
    for s in [before, after]:
        valid = valid & C.valid_pixels(load_composite(folder / f"{aoi}_{s}_composite.tif"))
    paths, numbers = write_change_maps(
        folder / f"{aoi}_{before}_forest_prob.tif", folder / f"{aoi}_{after}_forest_prob.tif", folder, prefix, valid
    )
    numbers["no_data_px"] = int((~valid).sum())
    (folder / "change.json").write_text(json.dumps(numbers, indent=1) + "\n")
    annual.write_record(record, inputs, params, paths + [folder / "change.json"])
    print(f"saved {', '.join(p.name for p in paths)} and change.json (numbers not printed)")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: make_yearly_change.py <aoi> <before> <after>")
    main(*sys.argv[1:])
