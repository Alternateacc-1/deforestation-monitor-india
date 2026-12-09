"""Forest probability of both seasons of a yearly run, with the released U-Net ensemble.

Usage: python scripts/predict/predict_pair.py <aoi> <before> <after> [--device cpu|cuda]
Both composites are predicted again in every run, with the same models. Models come from MODEL_DIR and are checked
against models/models-v2.sha256 first; only the full 3-seed ensemble is used. The default device is the CPU with 4
threads (fp32), as on the yearly runner; --device cuda is only for comparing with a GPU run, and a folder holds
either a CPU or a GPU prediction, never both (use another WORK_DIR).
Writes <aoi>_<season>_forest_prob.tif (NaN where the composite has no valid data) and models.json.
"""

import argparse
import json
import platform

import numpy as np

from defmon import annual
from defmon import predict as P
from defmon.change import valid_pixels

UNETS = ["unet_all_seed0_v2", "unet_all_seed1_v2", "unet_all_seed2_v2"]
THREADS = 4


def main(aoi, before, after, device_name="cpu"):
    import torch

    folder = annual.work_dir(aoi, after)
    annual.check_pair(folder, aoi, before, after)
    model_dir = P.model_dir()
    settings = P.release_models(UNETS, model_dir)  # hash check of the stats file and the 3 U-Nets
    model_files = {P.STATS_FILE: model_dir / P.STATS_FILE, **{s["file"]: s["path"] for s in settings.values()}}
    comps = {s: folder / f"{aoi}_{s}_composite.tif" for s in [before, after]}
    outs = [folder / f"{aoi}_{s}_forest_prob.tif" for s in [before, after]]
    inputs = {**{p.name: p for p in comps.values()}, **model_files}
    params = {"models": UNETS, "device": device_name, "threads": THREADS if device_name == "cpu" else None}
    record = folder / f"predict_{device_name}.json"
    other = "cuda" if device_name == "cpu" else "cpu"
    if (folder / f"predict_{other}.json").is_file():  # both write the same map names
        raise SystemExit(f"stop: {folder} already has a {other} prediction: use another WORK_DIR")
    if annual.up_to_date(record, inputs, params):
        print(f"predict {aoi} {before} {after}: up to date, skipped")
        return

    device = torch.device(device_name)
    if device_name == "cpu":
        torch.set_num_threads(THREADS)
    models = {m: P.load_unet(settings[m]["path"], device) for m in UNETS}
    for season, out in zip([before, after], outs):
        bands = P.load_composite(comps[season])
        probs = [P.unet_prob(bands, models[m], settings[m]["mean"], settings[m]["std"], device) for m in UNETS]
        prob = np.mean(probs, axis=0).astype("float32")
        prob[~valid_pixels(bands)] = np.nan  # a zero-filled input gives no evidence
        annual.write_cog(out, prob, comps[season], np.nan, "AVERAGE")
        print(f"saved {out.name}")

    info = {
        "release": "models-v2",
        "models": UNETS,
        "files_sha256": annual.file_hashes(model_files),
        "device": device_name,
        "torch_threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "cpu": platform.processor() or platform.machine(),
    }
    (folder / "models.json").write_text(json.dumps(info, indent=1) + "\n")
    annual.write_record(record, inputs, params, outs + [folder / "models.json"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="forest probability of both seasons", allow_abbrev=False)
    parser.add_argument("aoi")
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    main(args.aoi, args.before, args.after, args.device)
