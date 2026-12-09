"""Train a U-Net on one split scheme with one seed, then score its test pixels.

ResNet-34 encoder with ImageNet weights, 6 bands in. Schemes: honest / leaky_tiles / leaky_overlap (early stopping
on val), cv0-cv3 (fixed steps, writes out-of-fold maps) and all (the deployed model, no test).
"""

import os
import sys

from defmon.paths import ROOT

# ImageNet weights are cached in outputs/ (gitignored); this must be set before huggingface_hub is imported
os.environ["HF_HUB_CACHE"] = str(ROOT / "outputs" / "hf_cache")

import json  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
import segmentation_models_pytorch as smp  # noqa: E402
import torch  # noqa: E402

from defmon import metrics as M  # noqa: E402
from defmon import tracking  # noqa: E402
from defmon.losses import loss_fn  # noqa: E402

SCHEME = sys.argv[1]
SEED = int(sys.argv[2])
MAX_STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 4000  # a smaller number only for a quick smoke test
IS_CV = SCHEME.startswith("cv")  # cv0 .. cv3 = spatial block CV folds (see make_cv_folds.py)
IS_ALL = SCHEME == "all"  # trained on all of Hasdeo (metrics.all_windows), its test is Singrauli
FIXED = IS_CV or IS_ALL  # no val: fixed number of steps, last checkpoint
CONFIG = {
    "scheme": SCHEME,
    "seed": SEED,
    "model": "Unet",
    "encoder": "resnet34",
    "encoder_weights": "imagenet",
    "bands": "red,green,blue,nir,swir16,swir22",
    "batch": 8,
    "tile": 256,
    "max_steps": MAX_STEPS,
    "val_every": 200,
    "patience_checks": 10,
    "optimizer": "AdamW",
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "loss": "BCE + Dice, ignore 255",
    "augment": "flips + rot90",
    "amp": "fp16 autocast + GradScaler",
    "threshold": 0.5,
    "normalise": "per-band mean/std of this scheme's train pixels",
}
BAND_ORDER = [2, 1, 0, 3, 4, 5]  # file is blue, green, red, nir, swir16, swir22
TILE = M.TILE
LABELS_VERSION = "v2"  # labels from the stricter rule; v1 runs had no suffix
CONFIG["labels"] = LABELS_VERSION
name = f"unet_{SCHEME}_seed{SEED}_{LABELS_VERSION}" + ("" if MAX_STEPS == 4000 else "_smoke")  # smoke runs kept apart
EXPERIMENT = f"hasdeo_unet_{LABELS_VERSION}" if MAX_STEPS == 4000 else "hasdeo_unet_smoke"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
dev = torch.device("cuda")

# data: both seasons in RAM
labels = M.load_labels()
masks = M.split_masks(SCHEME, labels["t1"].shape)
images = {}
for s in M.SEASONS:
    src = rasterio.open(M.ROOT / "data" / f"{M.AOI}_{s}_composite.tif")
    assert list(src.descriptions) == ["blue", "green", "red", "nir", "swir16", "swir22"]
    images[s] = src.read()[BAND_ORDER]

# normalise with the train pixels of this scheme only (both seasons)
train_px = np.concatenate([images[s][:, masks[s]["train"]] for s in M.SEASONS], axis=1)
mean = np.nanmean(train_px, axis=1)
std = np.nanstd(train_px, axis=1)
del train_px
for s in M.SEASONS:
    images[s] = np.nan_to_num((images[s] - mean[:, None, None]) / std[:, None, None], nan=0.0).astype("float32")
CONFIG["band_mean"] = [round(float(x), 5) for x in mean]
CONFIG["band_std"] = [round(float(x), 5) for x in std]

train_samples = M.samples(SCHEME, "train")
rng = np.random.default_rng(SEED)


def train_batch():
    # 8 random train windows with random flips / 90-degree rotations
    xs, ys = [], []
    for i in rng.integers(0, len(train_samples), CONFIG["batch"]):
        s, r0, c0 = train_samples[i]
        x = images[s][:, r0 : r0 + TILE, c0 : c0 + TILE]
        y = labels[s][r0 : r0 + TILE, c0 : c0 + TILE]
        k = rng.integers(0, 4)
        x, y = np.rot90(x, k, axes=(1, 2)), np.rot90(y, k)
        if rng.random() < 0.5:
            x, y = x[:, :, ::-1], y[:, ::-1]
        xs.append(x.copy())
        ys.append(y.copy())
    x = torch.from_numpy(np.stack(xs)).to(dev)
    y = torch.from_numpy(np.stack(ys).astype("int64"))[:, None].to(dev)
    return x, y


@torch.no_grad()
def predict(split):
    # forest probability maps for all kept windows of a split; overlapping windows are averaged
    model.eval()
    prob_sum = {s: np.zeros(labels[s].shape, "float32") for s in M.SEASONS}
    n = {s: np.zeros(labels[s].shape, "float32") for s in M.SEASONS}
    wins = M.samples(SCHEME, split)
    for i in range(0, len(wins), 16):
        chunk = wins[i : i + 16]
        x = torch.from_numpy(np.stack([images[s][:, r0 : r0 + TILE, c0 : c0 + TILE] for s, r0, c0 in chunk])).to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            p = torch.sigmoid(model(x).float())[:, 0].cpu().numpy()
        for (s, r0, c0), pi in zip(chunk, p):
            prob_sum[s][r0 : r0 + TILE, c0 : c0 + TILE] += pi
            n[s][r0 : r0 + TILE, c0 : c0 + TILE] += 1
    model.train()
    return {s: prob_sum[s] / np.maximum(n[s], 1) for s in M.SEASONS}


model = smp.Unet("resnet34", encoder_weights="imagenet", in_channels=6, classes=1).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
scaler = torch.amp.GradScaler("cuda")
ckpt = M.ROOT / "outputs" / "models" / f"{name}.pt"
ckpt.parent.mkdir(parents=True, exist_ok=True)
ckpt_rel = ckpt.relative_to(M.ROOT).as_posix()  # no local folder names in metrics or MLflow

tracking.start(EXPERIMENT)
with mlflow.start_run(run_name=name):
    mlflow.log_params({k: str(v) for k, v in CONFIG.items()})
    mlflow.log_param("best_checkpoint", ckpt_rel)
    best, best_step, bad_checks, losses, history = -1.0, 0, 0, [], []
    t0 = time.time()
    model.train()
    for step in range(1, MAX_STEPS + 1):
        x, y = train_batch()
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        loss = loss_fn(logits.float(), y)  # loss in fp32
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.item())
        if FIXED and step % CONFIG["val_every"] == 0:  # no val: only log the train loss
            train_loss = float(np.mean(losses))
            losses = []
            history.append({"step": step, "train_loss": train_loss})
            mlflow.log_metrics({"train_loss": train_loss}, step=step)
            print(f"step {step}: train loss {train_loss:.4f}, {time.time() - t0:.0f} s", flush=True)
        elif step % CONFIG["val_every"] == 0:
            val = M.scores(M.val_counts({s: p > 0.5 for s, p in predict("val").items()}, labels, masks))
            train_loss = float(np.mean(losses))
            losses = []
            history.append(
                {
                    "step": step,
                    "train_loss": train_loss,
                    "val_miou": val["miou"],
                    "val_balanced_acc": val["balanced_acc"],
                }
            )
            mlflow.log_metrics(
                {"train_loss": train_loss, "val_miou": val["miou"], "val_balanced_acc": val["balanced_acc"]}, step=step
            )
            if val["miou"] > best:
                best, best_step, bad_checks = val["miou"], step, 0
                torch.save(model.state_dict(), ckpt)
            else:
                bad_checks += 1
            print(
                f"step {step}: train loss {train_loss:.4f}, val mIoU {val['miou']:.4f} "
                f"(best {best:.4f} @ {best_step}), "
                f"{time.time() - t0:.0f} s",
                flush=True,
            )
            if bad_checks >= CONFIG["patience_checks"]:
                print("early stop", flush=True)
                break

    if FIXED:  # fixed number of steps, keep the last checkpoint
        torch.save(model.state_dict(), ckpt)
        best_step, best = step, float("nan")  # no val score in CV
    if IS_ALL:  # nothing to test on in Hasdeo: save the config (with band_mean / band_std) and stop here
        out_json = M.ROOT / "outputs" / "metrics" / f"{name}.json"
        out_json.write_text(
            json.dumps(
                M.clean_json(
                    {
                        "config": CONFIG,
                        "checkpoint": ckpt_rel,
                        "steps_run": step,
                        "train_seconds": round(time.time() - t0),
                        "train_windows": len(train_samples),
                        "history": history,
                    }
                ),
                indent=1,
            )
        )
        mlflow.log_artifact(str(out_json))
        print(f"{name}: {step} steps, {len(train_samples)} train windows, last checkpoint {ckpt}", flush=True)
        mlflow.end_run()  # close the run as finished before leaving the with block early
        sys.exit()
    # test with the best (CV: last) checkpoint
    model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True))
    probs = predict("test")
    if IS_CV:  # out-of-fold probabilities: keep the quadrant only, NaN elsewhere
        oof_dir = M.ROOT / "outputs" / "oof"
        oof_dir.mkdir(parents=True, exist_ok=True)
        for s in M.SEASONS:
            probs[s] = np.where(masks[s]["test"], probs[s], np.nan).astype("float32")
            M.save_map(probs[s], oof_dir / f"{name}_{s}_prob.tif")
    rows = M.test_rows({s: p > 0.5 for s, p in probs.items()}, labels, masks, "unet", SCHEME)
    pooled = [r for r in rows if r["season"] == "pooled" and r["subset"] == "all"][0]
    print(
        f"{name}: best val mIoU {best:.4f} at step {best_step}; test mIoU {pooled['miou']:.4f}, "
        f"bal. acc {pooled['balanced_acc']:.4f}, F1 forest {pooled['f1_forest']:.4f}, "
        f"F1 non-forest {pooled['f1_nonforest']:.4f}",
        flush=True,
    )

    out_json = M.ROOT / "outputs" / "metrics" / f"{name}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            M.clean_json(
                {
                    "config": CONFIG,
                    "best_checkpoint": ckpt_rel,
                    "best_step": best_step,
                    "best_val_miou": best,
                    "steps_run": step,
                    "train_seconds": round(time.time() - t0),
                    "history": history,
                    "test": rows,
                }
            ),
            indent=1,
        )
    )

    # picture of the t2 test area: true colour | label | prediction
    t = masks["t2"]["test"]
    rr, cc = np.nonzero(t.any(1))[0], np.nonzero(t.any(0))[0]
    win = (slice(rr[0], rr[-1] + 1), slice(cc[0], cc[-1] + 1))
    rgb = rasterio.open(M.ROOT / "data" / f"{M.AOI}_t2_composite.tif").read([3, 2, 1])
    rgb = np.nan_to_num(np.clip(rgb[:, win[0], win[1]].transpose(1, 2, 0) / 0.3, 0, 1))
    colours = np.array([[0.9, 0.8, 0.5], [0.1, 0.5, 0.1]])  # non-forest tan, forest green
    lab = labels["t2"][win]
    lab_rgb = np.where((lab == 255)[..., None], 0.6, colours[np.minimum(lab, 1)])  # grey = ignore
    pred_rgb = np.where(t[win][..., None], colours[(probs["t2"][win] > 0.5).astype(int)], 1.0)  # white = not test
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    for ax, img, title in [
        (axes[0], rgb, "S2 t2"),
        (axes[1], lab_rgb, "label (green forest, tan non-forest, grey ignore)"),
        (axes[2], pred_rgb, "U-Net prediction (test tiles only)"),
    ]:
        ax.imshow(img, interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"{name}: t2 test area, test mIoU (t1 + t2) {pooled['miou']:.3f}")
    fig.tight_layout()
    png = M.ROOT / "outputs" / f"{name}_test.png"
    fig.savefig(png, dpi=80)

    extra = {} if IS_CV else {"best_val_miou": best}  # CV has no val
    mlflow.log_metrics({**extra, "best_step": best_step, **M.flat_metrics(rows)})
    mlflow.log_artifact(str(out_json))
    mlflow.log_artifact(str(png))
