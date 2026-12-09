"""Apply models fitted on Hasdeo (U-Net ensemble, LightGBM, NDVI threshold) to the whole composite grid of an AOI.

Nothing is fitted, no labels are read and no scores are printed, so a hold-out map stays unseen until its points
are labelled.

Usage: python scripts/predict/predict_map.py <aoi> <season> <out_name> <model> [<model> ...] [--phase1]
By default the models are the released ones in MODEL_DIR (default outputs/models; a relative MODEL_DIR is taken
from the current folder), checked against models/models-v2.sha256. --phase1 reads the Phase 1 files
(outputs/metrics, outputs/models) without a hash check, for strip, CV and retrained models.
"""

import argparse

import numpy as np
import rioxarray

from defmon import predict as P
from defmon.paths import ROOT

parser = argparse.ArgumentParser(description="forest map of one AOI and season", allow_abbrev=False)  # no --ph
parser.add_argument("aoi")
parser.add_argument("season")
parser.add_argument("out_name")
parser.add_argument("models", nargs="+")
parser.add_argument("--phase1", action="store_true", help="Phase 1 model files, no hash check")
args = parser.parse_args()
MODELS = args.models

if all(m.startswith("unet_") for m in MODELS):
    kind = "unet"
elif MODELS == ["lgbm_all_v2"]:
    kind = "lgbm"
elif MODELS == ["ndvi_all_v2"]:
    kind = "ndvi"
else:
    raise SystemExit(f"unknown model list {MODELS}")

if args.phase1:
    settings, read = P.phase1_models(MODELS)
    names = ", ".join(p.relative_to(ROOT).as_posix() for p in read)
    print(f"--phase1: sha256 not checked; read {names}")
else:
    folder = P.model_dir()
    settings = P.release_models(MODELS, folder)
    print(f"models from {folder}, sha256 checked against {P.HASH_FILE.name}")

comp_path = ROOT / "data" / f"{args.aoi}_{args.season}_composite.tif"
bands = P.load_composite(comp_path)

if kind == "unet":
    dev = P.pick_device()
    probs = []
    for m in MODELS:
        s = settings[m]
        probs.append(P.unet_prob(bands, P.load_unet(s["path"], dev), s["mean"], s["std"], dev))
    out = np.mean(probs, axis=0)
elif kind == "lgbm":
    out = P.lgbm_prob(bands, settings[MODELS[0]]["path"])
else:
    out = P.ndvi_pred(bands, settings[MODELS[0]]["threshold"])

template = rioxarray.open_rasterio(comp_path).isel(band=[0])
template.attrs.pop("long_name", None)  # the composite's 6 band names don't fit a 1-band map
path = ROOT / "outputs" / args.aoi / f"{args.aoi}_{args.season}_{args.out_name}.tif"
path.parent.mkdir(parents=True, exist_ok=True)
template.copy(data=out.astype("float32")[None]).rio.write_nodata(np.nan).rio.to_raster(path, driver="COG")
print(f"saved {path} ({len(MODELS)} model(s): {', '.join(MODELS)})")
