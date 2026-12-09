"""parity_fixtures_v2.npz: 4 fixed windows of the hasdeo_large t2 composite and the released models' output on them.

Usage: python scripts/predict/make_parity_fixtures.py <out.npz>
Needs a CUDA GPU: each U-Net runs on every window once on the GPU (fp16 autocast) and once on the CPU (fp32);
LightGBM runs on the CPU. Each window is predicted as its own 256 x 256 grid (one tile, no overlap averaging).
Another machine can predict the same input crops and compare with these arrays.
"""

import sys
from pathlib import Path

import numpy as np

from defmon import predict as P
from defmon.paths import ROOT

SEED = 20261209
N_WINDOWS = 4


def pick_windows(valid, n=N_WINDOWS, seed=SEED):
    """(row, col) offsets of n fully valid, non-overlapping 256 px windows, drawn from the stride-128 positions."""
    H, W = valid.shape
    candidates = [(r, c) for r in range(0, H - P.TILE + 1, P.STRIDE) for c in range(0, W - P.TILE + 1, P.STRIDE)]
    full = [(r, c) for r, c in candidates if valid[r : r + P.TILE, c : c + P.TILE].all()]
    picks = []
    for i in np.random.default_rng(seed).permutation(len(full)):
        r, c = full[i]
        # two windows overlap when both their row and column ranges overlap
        if all(abs(r - r2) >= P.TILE or abs(c - c2) >= P.TILE for r2, c2 in picks):
            picks.append((r, c))
        if len(picks) == n:
            return picks
    raise SystemExit(f"only {len(picks)} non-overlapping fully valid windows, {n} needed")


if __name__ == "__main__":
    import torch

    out = Path(sys.argv[1])
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA GPU: the fixtures need the GPU fp16 run")

    bands = P.load_composite(ROOT / "data" / "hasdeo_large_t2_composite.tif")
    offsets = pick_windows(~np.isnan(bands).any(axis=0))
    crops = np.stack([bands[:, r : r + P.TILE, c : c + P.TILE] for r, c in offsets])
    del bands
    print(f"windows (row, col): {offsets}")

    folder = P.model_dir()
    members = P.load_stats(folder)["unet"]["ensemble"]["members"]
    models = P.release_models(members + ["lgbm_all_v2"], folder)
    result = {"offsets": np.array(offsets, "int32"), "inputs": crops}
    for device, label in [(torch.device("cuda"), "gpu_fp16"), (torch.device("cpu"), "cpu_fp32")]:
        per_seed = []
        for name in members:
            s = models[name]
            model = P.load_unet(s["path"], device)
            probs = np.stack([P.unet_prob(crop, model, s["mean"], s["std"], device) for crop in crops])
            result[f"{name}_{label}"] = probs
            per_seed.append(probs)
            del model
        result[f"unet_deployed_{label}"] = np.mean(per_seed, axis=0)
        print(f"U-Nets done on {label}")
    result["lgbm_all_v2_cpu"] = np.stack([P.lgbm_prob(crop, models["lgbm_all_v2"]["path"]) for crop in crops])
    np.savez_compressed(out, **result)
    print(f"saved {out}: {', '.join(result)}")
