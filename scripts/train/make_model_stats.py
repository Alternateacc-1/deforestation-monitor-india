"""model_stats_v2.json: what predict_map.py needs to use the released models, copied from the training metrics files.

Usage: python scripts/train/make_model_stats.py <out.json>
Numbers are copied, not recomputed. Nothing else is copied: the metrics files also hold the local checkpoint path,
which must not be published.
"""

import json
import sys
from pathlib import Path

from defmon import predict as P
from defmon.paths import ROOT

UNETS = ["unet_all_seed0_v2", "unet_all_seed1_v2", "unet_all_seed2_v2"]


def build(metrics_dir):
    def read(name):
        return json.loads((Path(metrics_dir) / f"{name}.json").read_text())

    unets = {}
    for name in UNETS:
        c = read(name)["config"]
        assert c["scheme"] == "all" and c["labels"] == "v2" and c["bands"] == ",".join(P.UNET_BANDS)
        assert c["encoder"] == "resnet34" and c["tile"] == P.TILE
        unets[name] = {"file": f"{name}.pt", "band_mean": c["band_mean"], "band_std": c["band_std"]}
    lgbm = read("lgbm_all_v2")["config"]
    assert lgbm["scheme"] == "all" and lgbm["labels"] == "v2" and lgbm["features"] == P.LGBM_FEATURES
    ndvi = read("ndvi_all_v2")
    assert ndvi["config"]["scheme"] == "all" and ndvi["config"]["labels"] == "v2"
    return {
        "release": "models-v2",
        "file_bands": P.FILE_BANDS,
        "unet": {
            "architecture": "segmentation_models_pytorch Unet, resnet34 encoder, 6 input bands, 1 output (forest)",
            "bands": P.UNET_BANDS,
            "normalise": "(band - band_mean) / band_std per model, then NaN set to 0",
            "tile": P.TILE,
            "stride": P.STRIDE,
            "models": unets,
            "ensemble": {"name": "unet_deployed", "members": UNETS, "rule": "mean of the member probabilities"},
        },
        "lgbm": {
            "models": {"lgbm_all_v2": {"file": "lgbm_all_v2.txt"}},
            "features": P.LGBM_FEATURES,
            "indices": P.INDEX_FORMULAS,
            "output": "forest probability",
        },
        "ndvi": {
            "models": {"ndvi_all_v2": {"threshold": ndvi["threshold"]}},
            "formula": P.INDEX_FORMULAS["ndvi"],
            "rule": "forest where NDVI > threshold",
        },
    }


if __name__ == "__main__":
    out = Path(sys.argv[1])
    stats = build(ROOT / "outputs" / "metrics")
    out.write_text(json.dumps(stats, indent=1) + "\n", newline="\n")  # LF on Windows too, same bytes everywhere
    print(f"saved {out}")
