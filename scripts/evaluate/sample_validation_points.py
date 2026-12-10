"""Draw the 80-point Hasdeo validation sample of the pilot pair (Dec 2024-Jan 2025 -> Dec 2025-Jan 2026).

Usage: python scripts/evaluate/sample_validation_points.py <runner folder> <Dec 2024-Jan 2025 composite>
       <LightGBM change folder> <sheet folder> <draw number>

Rules: docs/PREREGISTRATION.md (2026-12-10 and 2026-12-11); the code is src/defmon/validation.py. Writes the key and
the strata json to data/ (never opened before the labels are committed) and the blind sheet to <sheet folder>.
Nothing is ever overwritten: a redraw gets the next draw number. Prints the fixed plan, the seed, the two change
map checksums and the file paths only.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform

from defmon import change as C
from defmon import validation as V
from defmon.paths import ROOT
from defmon.predict import HASH_FILE, load_composite, read_hash_list, sha256


def read(path):
    with rasterio.open(path) as src:
        return src.read(1), (src.crs, src.transform, src.shape)


def code_version():
    # commit of this code and whether it has uncommitted changes (recorded, the real draw needs a clean checkout)
    repo = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
        status = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True
        ).stdout
    except FileNotFoundError:  # no git installed (e.g. the CI image)
        return "unknown", None
    return commit.strip() or "unknown", bool(status.strip())


def main(runner, before_path, lgbm_folder, sheet_folder, draw):
    runner, before_path, lgbm_folder, sheet_folder = map(Path, [runner, before_path, lgbm_folder, sheet_folder])
    if not draw.isdigit() or int(draw) < 1:
        raise SystemExit("stop: the draw number is 1, 2, ...")
    stem = f"{V.PREFIX}_9b_draw{int(draw)}"
    key_path = ROOT / "data" / f"{stem}_key.csv"
    strata_path = ROOT / "data" / f"{stem}_strata.json"
    sheet_path = sheet_folder / f"{stem}_to_label.csv"
    for p in [key_path, strata_path, sheet_path]:
        if p.exists():
            raise SystemExit(f"stop: {p} already exists; a redraw needs the next draw number. Nothing written")

    # inputs, each checked by sha256
    manifest, hashes = V.check_runner(runner)
    before_sha = V.check_before_composite(before_path, manifest)
    lgbm_path = lgbm_folder / V.LGBM_CHANGE
    record = json.loads((lgbm_folder / V.LGBM_RECORD).read_text())
    after_name = V.RUNNER_FILES["after_composite"]
    lgbm_sha = sha256(lgbm_path)
    if (
        record["release_tag"] != manifest["release_tag"]
        or record["inputs"].get(before_path.name) != before_sha
        or record["inputs"].get(after_name) != hashes[after_name]
        or record["inputs"].get(f"{V.LGBM_MODEL}.txt") != read_hash_list(HASH_FILE)[f"{V.LGBM_MODEL}.txt"]
        or record["rule"] != [C.P_BEFORE, C.P_AFTER, C.MIN_PX]
        or record["mask"] != "all 6 bands valid in both composites"
        or record["output"] != {V.LGBM_CHANGE: lgbm_sha}
    ):
        raise SystemExit("stop: the LightGBM change map was not made from these inputs")

    u_change, grid = read(runner / V.RUNNER_FILES["change"])
    l_change, l_grid = read(lgbm_path)
    p_before, b_grid = read(runner / V.RUNNER_FILES["p_before"])
    p_after, a_grid = read(runner / V.RUNNER_FILES["p_after"])
    if not (grid == l_grid == b_grid == a_grid):
        raise SystemExit("stop: the maps are not on one grid")
    valid = np.ones(u_change.shape, bool)
    for path in [before_path, runner / after_name]:
        with rasterio.open(path) as src:
            if (src.crs, src.transform, src.shape) != grid:
                raise SystemExit("stop: a composite is not on the maps' grid")
        valid &= C.valid_pixels(load_composite(path))

    strata = V.make_strata(u_change, l_change, p_before, p_after, valid)
    crs, tf, _ = grid
    assert tf.b == 0 and tf.d == 0 and crs.is_projected, "pixel-centre formula needs a north-up grid in metres"
    points, facts = V.draw_sample(strata, tf, np.random.default_rng(V.SEED))

    df = pd.DataFrame(points, columns=["row", "col", "stratum"])
    df.insert(0, "point_id", np.arange(1, len(df) + 1))
    df["x"] = tf.c + (df["col"] + 0.5) * tf.a
    df["y"] = tf.f + (df["row"] + 0.5) * tf.e
    lon, lat = transform(crs, "EPSG:4326", df["x"].tolist(), df["y"].tolist())
    df["lat"], df["lon"] = np.round(lat, 6), np.round(lon, 6)

    commit, dirty = code_version()
    info = {
        "draw": int(draw),
        "release_tag": manifest["release_tag"],
        "run_id": manifest["github_run"]["GITHUB_RUN_ID"],
        "pilot_commit": manifest["code"]["commit"],
        "sampler_commit": commit,
        "sampler_dirty": dirty,
        "sha256": {
            before_path.name: before_sha,
            **{name: hashes[name] for name in V.RUNNER_FILES.values()},
            V.LGBM_CHANGE: lgbm_sha,
            **{k: v for k, v in record["inputs"].items() if k.startswith(V.LGBM_MODEL)},
        },
        "lightgbm_version": record["lightgbm_version"],
        "seed": V.SEED,
        "planned": V.PLAN,
        "not_covered_px": int((strata == 0).sum()),
        **facts,
    }
    sheet_folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(key_path, index=False)
    strata_path.write_text(json.dumps(info, indent=1) + "\n")
    sheet = df[["point_id", "lat", "lon"]].copy()
    sheet["my_label_t1"] = ""  # forest / non-forest / unsure, Dec 2024 - Jan 2025
    sheet["my_label_t2"] = ""  # the same, Dec 2025 - Jan 2026
    sheet["small_clearing"] = ""  # 1 = cleared patch clearly smaller than about 1 ha
    sheet.to_csv(sheet_path, index=False)

    plan = " / ".join(f"{h} {n}" for h, n in V.PLAN.items())
    print(f"80 points (planned {plan}), seed {V.SEED}")
    print(f"  U-Net change map sha256 {hashes[V.RUNNER_FILES['change']]}")
    print(f"  LightGBM change map sha256 {lgbm_sha}")
    print(f"  key + strata (not opened before the labels are committed): {key_path}, {strata_path}")
    print(f"  blind sheet: {sheet_path}")


if __name__ == "__main__":
    if len(sys.argv) != 6:
        raise SystemExit(
            "usage: sample_validation_points.py <runner folder> <before composite> <lgbm folder> <sheet folder> <draw>"
        )
    main(*sys.argv[1:])
