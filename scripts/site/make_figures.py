"""Make the two README figures from released files and committed numbers.

hero: true colour of one Hasdeo crop before and after, with the detected change of audit-2026-hasdeo outlined.
The crop is the 400 x 400 px window with the most detected change, so it is not representative of the whole area.
Inputs (check their sha256 first): composites-v1 hasdeo_large_t2_composite.tif (Dec 2024-Jan 2025),
audit-2026-hasdeo hasdeo_large_dj2026_composite.tif and hasdeo_large_dj2025_dj2026_change.tif.

gap: overall accuracy against hand-labelled points, numbers copied from MODEL_CARD.md (nothing recomputed).

Usage: python scripts/site/make_figures.py BEFORE AFTER CHANGE OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from PIL import Image  # noqa: E402

SIZE = 400  # crop size in pixels (10 m), so 4 x 4 km
CREDIT = "Contains modified Copernicus Sentinel data 2024-2026"
OUTLINE = "#e24d8b"
TEXT = "#191919"
MUTED = "#666666"


def rgb(path, row, col):
    # bands are blue, green, red, nir, swir16, swir22; true colour = red, green, blue
    with rasterio.open(path) as src:
        assert list(src.descriptions[:3]) == ["blue", "green", "red"]
        win = rasterio.windows.Window(col, row, SIZE, SIZE)
        return np.stack([src.read(b, window=win) for b in (3, 2, 1)], axis=-1)


def stretch(images):
    # one 2-98 percentile stretch per band for both images, so colours compare
    both = np.concatenate([im.reshape(-1, 3) for im in images])
    lo, hi = np.nanpercentile(both, 2, axis=0), np.nanpercentile(both, 98, axis=0)
    return [np.nan_to_num(np.clip((im - lo) / (hi - lo), 0, 1)) for im in images]


def hero(before, after, change, out):
    with rasterio.open(change) as src:
        mapped = src.read(1) == 1
    # window with the most detected change, on a 50 px grid
    total = np.pad(mapped.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    best = None
    for r in range(0, mapped.shape[0] - SIZE + 1, 50):
        for c in range(0, mapped.shape[1] - SIZE + 1, 50):
            n = total[r + SIZE, c + SIZE] - total[r, c + SIZE] - total[r + SIZE, c] + total[r, c]
            if best is None or n > best[0]:
                best = (n, r, c)
    _, row, col = best
    crop = mapped[row : row + SIZE, col : col + SIZE]
    a, b = stretch([rgb(before, row, col), rgb(after, row, col)])

    fig, axes = plt.subplots(1, 2, figsize=(10, 5.4), dpi=110)
    for ax, im, title in [(axes[0], a, "Dec 2024-Jan 2025"), (axes[1], b, "Dec 2025-Jan 2026")]:
        ax.imshow(im)
        ax.set_title(title, color=TEXT, fontsize=12)
        ax.set_axis_off()
        ax.plot([20, 120], [SIZE - 20, SIZE - 20], color="white", linewidth=3)  # 100 px = 1 km
        ax.text(70, SIZE - 30, "1 km", color="white", ha="center", fontsize=10)
    axes[1].contour(crop, levels=[0.5], colors=OUTLINE, linewidths=1.5)
    axes[1].plot([], [], color=OUTLINE, label="detected canopy change (1 ha rule)")
    axes[1].legend(loc="upper right", fontsize=9, framealpha=0.85)
    fig.text(
        0.5,
        0.02,
        f"Hasdeo Arand, 4 x 4 km crop chosen to show change (not representative). {CREDIT}.",
        ha="center",
        color=MUTED,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    Image.open(out).convert("RGB").quantize(colors=256).save(out, optimize=True)  # keeps the png small
    print(f"{out.name}: crop row {row}, col {col}, {int(crop.sum())} change px")


def gap(out):
    # MODEL_CARD.md: Hasdeo 2024-25 vs hand check (out-of-fold models) 77.0 / 79.7 / 79.7% (SE 4.8 each);
    # Singrauli 2024-25 (released models, region never seen) 86.2 / 87.1 / 83.0% (SE 4.1 / 4.0 / 4.7)
    models = ["U-Net", "LightGBM", "NDVI threshold"]
    colours = ["#257de0", "#f47230", "#00b894"]
    hasdeo, singrauli = "Hasdeo 2024-25\n(out-of-fold)", "Singrauli 2024-25\n(held-out region)"
    acc = {hasdeo: [77.0, 79.7, 79.7], singrauli: [86.2, 87.1, 83.0]}
    se = {hasdeo: [4.8, 4.8, 4.8], singrauli: [4.1, 4.0, 4.7]}

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=110)
    width = 0.26
    for i, (model, colour) in enumerate(zip(models, colours)):
        xs = [g + (i - 1) * (width + 0.02) for g in range(len(acc))]
        ys = [acc[k][i] for k in acc]
        ax.bar(xs, ys, width, color=colour, label=model, yerr=[se[k][i] for k in se], ecolor=MUTED, capsize=3)
        for x, y in zip(xs, ys):
            ax.text(x, 2, f"{y:.1f}", ha="center", color="white", fontsize=9)
    ax.set_xticks(range(len(acc)), list(acc))
    ax.set_ylim(0, 100)
    ax.set_ylabel("overall accuracy vs hand-labelled points (%)", color=TEXT)
    ax.set_title(
        "U-Net mIoU on held-out automatic labels: 0.9989. Against hand-labelled points:",
        color=TEXT,
        fontsize=11,
        loc="left",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    fig.text(0.01, 0.01, "Error bars: 1 SE. Source: MODEL_CARD.md.", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"{out.name}: written")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    out_dir = Path(sys.argv[4])
    out_dir.mkdir(parents=True, exist_ok=True)
    hero(sys.argv[1], sys.argv[2], sys.argv[3], out_dir / "hero.png")
    gap(out_dir / "evaluation_gap.png")
