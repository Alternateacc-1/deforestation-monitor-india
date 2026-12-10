"""LightGBM change map of the Hasdeo pilot pair, for the validation sample and test only (never published).

Usage: python scripts/evaluate/make_validation_lgbm_change.py <runner folder> <Dec 2024-Jan 2025 composite> <out folder>
MODEL_DIR = the models-v2 folder (lgbm_all_v2.txt is hash-checked against models/models-v2.sha256).

The released LightGBM model on the pilot's two composites (both checked by sha256), then the U-Net map's rule and code:
candidates with the valid mask, 3 x 3 opening, patches >= 1 ha, 255 where a composite has no valid data. Written on
the grid of the runner's U-Net change map. Prints file names and checksums only; no pixel number is computed.
"""

import json
import sys
from pathlib import Path

import lightgbm

from defmon import annual
from defmon import change as C
from defmon import validation as V
from defmon.predict import lgbm_prob, load_composite, release_models, sha256


def main(runner, before_path, out):
    runner, before_path, out = Path(runner), Path(before_path), Path(out)
    out_tif, record = out / V.LGBM_CHANGE, out / V.LGBM_RECORD
    if out_tif.exists() or record.exists():
        raise SystemExit(f"stop: {out_tif.name} or {record.name} already exists in {out}; nothing written")
    manifest, hashes = V.check_runner(runner)
    before_sha = V.check_before_composite(before_path, manifest)
    model = release_models([V.LGBM_MODEL])[V.LGBM_MODEL]  # hash-checked
    after_path = runner / V.RUNNER_FILES["after_composite"]

    bands_before, bands_after = load_composite(before_path), load_composite(after_path)
    valid = C.valid_pixels(bands_before) & C.valid_pixels(bands_after)
    p_before = lgbm_prob(bands_before, model["path"])
    p_after = lgbm_prob(bands_after, model["path"])
    del bands_before, bands_after
    lgbm_change, _ = C.loss_map(C.candidates(p_before, p_after, valid), C.MIN_PX)

    out.mkdir(parents=True, exist_ok=True)
    annual.write_cog(out_tif, C.yearly_map(lgbm_change, valid), runner / V.RUNNER_FILES["change"], C.NODATA, "NEAREST")
    info = {
        "what": "LightGBM 1 ha change map of the Hasdeo pilot pair, for the validation only",
        "release_tag": manifest["release_tag"],
        "inputs": {
            before_path.name: before_sha,
            after_path.name: hashes[after_path.name],
            model["file"]: sha256(model["path"]),
        },
        "lightgbm_version": lightgbm.__version__,
        "rule": [C.P_BEFORE, C.P_AFTER, C.MIN_PX],
        "mask": "all 6 bands valid in both composites",
        "output": {out_tif.name: sha256(out_tif)},
    }
    record.write_text(json.dumps(info, indent=1) + "\n")
    print(f"saved {out_tif}")
    print(f"  sha256 {info['output'][out_tif.name]}")
    print(f"  record {record}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: make_validation_lgbm_change.py <runner folder> <before composite> <out folder>")
    main(*sys.argv[1:])
