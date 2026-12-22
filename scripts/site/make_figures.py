"""Make the README figures from released files and committed numbers, in the site's colours and type (run by hand).

hero: one Hasdeo crop in both winters, natural colour, with the published change patches of audit-2026-hasdeo outlined
in yellow. The crop is the 400 x 400 px (4 x 4 km) window with the most patch area, so it is not representative of the
whole area. Display only, under the pre-registration entry of 2026-12-21: the composites listed there, the same colour
setting as the site (scripts/site/make_basemap.py), change drawn only from the published patch polygons. Writes
hero.jpg, both winters side by side.

gap: overall accuracy against hand-labelled points with 1 SE, numbers copied from MODEL_CARD.md (nothing recomputed),
in a light and a dark version (evaluation_gap.png, evaluation_gap_dark.png).

Usage: python scripts/site/make_figures.py BEFORE AFTER PATCHES OUT_DIR
  BEFORE   composites-v1 hasdeo_large_t2_composite.tif (Dec 2024-Jan 2025)
  AFTER    audit-2026-hasdeo hasdeo_large_dj2026_composite.tif (Dec 2025-Jan 2026)
  PATCHES  audit-2026-hasdeo hasdeo_large_dj2025_dj2026_patches.geojson
Every input is checked by sha256 first. Needs matplotlib, Pillow, rasterio and fontTools with brotli (to read the
site's woff2 fonts).
"""

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from fontTools.ttLib import TTFont  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from rasterio.features import rasterize  # noqa: E402
from rasterio.warp import transform_geom  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("make_basemap", ROOT / "scripts" / "site" / "make_basemap.py")
basemap = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(basemap)

PATCHES_SHA256 = "deb6039e63ac5388573bd4f4626aed71df2dcc6aa6d7fa13a58466d7709f5862"  # audit-2026-hasdeo SHA256SUMS
SIZE = 400  # crop size in composite pixels (10 m), so 4 x 4 km
SCALE = 2  # each composite pixel drawn as 2 x 2 screen pixels in the still
CREDIT = "Contains modified Copernicus Sentinel data 2024-2026"
INK, FOG, MARK, TEAL = "#16181c", "#f4f5f2", "#ffd400", "#17697a"
WINTERS = ("Winter 2024-25", "Winter 2025-26")


def fonts():
    """The site's two typefaces as TrueType files in a temporary folder: {weight name: path}."""
    out = Path(tempfile.mkdtemp())
    paths = {}
    for name in ["atkinson-400", "atkinson-700", "national-park-latin"]:
        font = TTFont(ROOT / "site" / "fonts" / f"{name}.woff2")
        font.flavor = None
        font.save(out / f"{name}.ttf")
        paths[name] = out / f"{name}.ttf"
        font_manager.fontManager.addfont(str(paths[name]))
    return paths


def check(path, sha):
    if basemap.sha256(path) != sha:
        sys.exit(f"stop: {path} is not the released file")


def crop(before, after, patches):
    """Natural colour of both winters and the patch mask, for the window with the most patch area."""
    with rasterio.open(before) as src:
        crs, transform, shape = src.crs, src.transform, src.shape
    shapes = [transform_geom("EPSG:4326", crs, f["geometry"]) for f in patches["features"]]
    mask = rasterize(shapes, out_shape=shape, transform=transform).astype(bool)
    total = np.pad(mask.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    best = None
    for r in range(0, shape[0] - SIZE + 1, 50):  # windows on a 50 px grid
        for c in range(0, shape[1] - SIZE + 1, 50):
            n = total[r + SIZE, c + SIZE] - total[r, c + SIZE] - total[r + SIZE, c] + total[r, c]
            if best is None or n > best[0]:
                best = (n, r, c)
    _, row, col = best
    window = rasterio.windows.Window(col, row, SIZE, SIZE)
    tone = basemap.TONE[("hasdeo", "natural")]
    pictures = []
    for path in (before, after):
        with rasterio.open(path) as src:
            bands = np.stack([src.read(src.descriptions.index(b) + 1, window=window) for b in ("red", "green", "blue")])
        pictures.append(basemap.colour(bands, tone))
    win_transform = rasterio.windows.transform(window, transform)
    local = [transform_geom("EPSG:4326", crs, f["geometry"]) for f in patches["features"]]
    return pictures, local, win_transform, (row, col, int(mask[row : row + SIZE, col : col + SIZE].sum()))


def outline_paths(shapes, win_transform, scale):
    """Patch rings in picture pixels."""
    inverse = ~win_transform
    rings = []
    for shape in shapes:
        polygons = shape["coordinates"] if shape["type"] == "MultiPolygon" else [shape["coordinates"]]
        for polygon in polygons:
            for ring in polygon:
                rings.append([tuple(v * scale for v in inverse * (x, y)) for x, y in ring])
    return rings


def draw_outline(draw, rings, width):
    for ring in rings:  # a dark edge under the yellow line, as on the site
        draw.line(ring + ring[:1], fill=INK, width=width + 3, joint="curve")
    for ring in rings:
        draw.line(ring + ring[:1], fill=MARK, width=width, joint="curve")


def panel(picture, scale):
    return Image.fromarray(picture).resize((SIZE * scale, SIZE * scale), Image.Resampling.LANCZOS)


def scale_bar(draw, x, y, scale, font):
    km = 100 * scale  # 100 composite pixels = 1 km
    draw.line([(x, y), (x + km, y)], fill="white", width=5)
    draw.text((x + km / 2, y - 14), "1 km", fill="white", font=font, anchor="ms")


def hero_still(pictures, rings, paths, out):
    side, pad, top, bottom = SIZE * SCALE, 32, 104, 116
    width = 2 * side + 3 * pad
    image = Image.new("RGB", (width, top + side + bottom), INK)
    draw = ImageDraw.Draw(image)
    head = ImageFont.truetype(str(paths["national-park-latin"]), 52)
    body = ImageFont.truetype(str(paths["atkinson-400"]), 30)
    bold = ImageFont.truetype(str(paths["atkinson-700"]), 32)
    small = ImageFont.truetype(str(paths["atkinson-400"]), 24)
    for i, (picture, winter) in enumerate(zip(pictures, WINTERS)):
        x = pad + i * (side + pad)
        tile = panel(picture, SCALE)
        if i == 1:
            draw_outline(ImageDraw.Draw(tile), rings, 4)
        image.paste(tile, (x, top))
        draw.text((x, top - 24), winter, fill="white", font=head, anchor="ls")
        scale_bar(draw, x + 24, top + side - 24, SCALE, small)
    # key and credit under the pictures
    y = top + side + 46
    x = pad + side + pad
    draw.line([(x, y - 10), (x + 48, y - 10)], fill=INK, width=12)
    draw.line([(x, y - 10), (x + 48, y - 10)], fill=MARK, width=7)
    draw.text((x + 62, y), "detected canopy change (1 ha rule)", fill="white", font=bold, anchor="ls")
    draw.text((pad, y), "Hasdeo Arand, natural colour, 4 x 4 km", fill="white", font=body, anchor="ls")
    draw.text((pad, y + 42), CREDIT, fill="#c9cdd0", font=small, anchor="ls")
    image.save(out, quality=88, optimize=True, progressive=True)


def gap(paths, out, dark):
    # MODEL_CARD.md: Hasdeo 2024-25 vs hand check (out-of-fold models) 77.0 / 79.7 / 79.7% (SE 4.8 each);
    # Singrauli 2024-25 (released models, region never seen) 86.2 / 87.1 / 83.0% (SE 4.1 / 4.0 / 4.7)
    regions = [
        ("Hasdeo, winter 2024-25", "out-of-fold models", [77.0, 79.7, 79.7], [4.8, 4.8, 4.8]),
        ("Singrauli, winter 2024-25", "released models, a region\nthey never saw", [86.2, 87.1, 83.0], [4.1, 4.0, 4.7]),
    ]
    methods = [
        ("U-Net", "#ffd400" if dark else "#16181c"),
        ("LightGBM", "#5fd3ea" if dark else TEAL),
        ("NDVI threshold", "#b9bec2" if dark else "#8a9296"),
    ]
    bg, fg, muted, grid = (INK, FOG, "#b9bec2", "#2c3036") if dark else ("white", INK, "#5b6166", "#e6e8e4")
    plt.rcParams.update({"font.family": "Atkinson Hyperlegible", "font.size": 12})
    fig, ax = plt.subplots(figsize=(9, 4.9), dpi=120, facecolor=bg)
    ax.set_facecolor(bg)
    y = 0
    ticks = []
    for name, note, values, ses in regions:
        # the range inside all three bars
        lo, hi = max(v - s for v, s in zip(values, ses)), min(v + s for v, s in zip(values, ses))
        shade = {"color": "#3a3510", "alpha": 1} if dark else {"color": MARK, "alpha": 0.25}
        ax.add_patch(plt.Rectangle((lo, y - 0.5), hi - lo, 3.0, lw=0, **shade))
        for i, ((method, colour), v, s) in enumerate(zip(methods, values, ses)):
            yy = y + i
            ax.errorbar(
                v,
                yy,
                xerr=s,
                fmt="o",
                color=colour,
                ecolor=colour,
                elinewidth=3,
                capsize=0,
                markersize=10,
                markeredgecolor=fg if dark else "white",
                markeredgewidth=1.5,
            )
            ax.text(v + s + 0.6, yy, f"{method}  {v:.1f}% (SE {s:.1f})", va="center", color=fg, fontsize=11)
        ticks.append((y + 1, f"{name}\n{note}"))
        y += 4
    ax.set_yticks([t for t, _ in ticks], [label for _, label in ticks], color=fg, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlim(65, 105)
    ax.set_xticks(range(70, 101, 10), [f"{v}%" for v in range(70, 101, 10)], color=muted)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=grid)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(
        0.015,
        0.95,
        "Checked against hand-labelled points, the three methods overlap",
        color=fg,
        fontsize=17,
        fontfamily="National Park",
        va="top",
    )
    fig.text(
        0.015,
        0.875,
        "Estimated overall accuracy, dot = estimate, bar = 1 standard error (SE). "
        "Shaded: the range all three bars share.\nOn automatic labels the U-Net scored 0.9989 (mIoU).",
        color=muted,
        fontsize=11,
        va="top",
        linespacing=1.4,
    )
    fig.text(0.015, 0.02, "Source: MODEL_CARD.md and docs/RESULTS.md.", color=muted, fontsize=10)
    fig.subplots_adjust(left=0.24, right=0.985, top=0.75, bottom=0.12)
    fig.savefig(out, facecolor=bg)
    plt.close(fig)


def main(argv):
    if len(argv) != 4:
        sys.exit(__doc__)
    before, after, patches, out_dir = (Path(a) for a in argv)
    check(before, basemap.COMPOSITES[("hasdeo", "dj2025")][1])
    check(after, basemap.COMPOSITES[("hasdeo", "dj2026")][1])
    check(patches, PATCHES_SHA256)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = fonts()
    pictures, shapes, win_transform, (row, col, n) = crop(before, after, json.loads(patches.read_text()))
    hero_still(pictures, outline_paths(shapes, win_transform, SCALE), paths, out_dir / "hero.jpg")
    gap(paths, out_dir / "evaluation_gap.png", dark=False)
    gap(paths, out_dir / "evaluation_gap_dark.png", dark=True)
    for name in ["hero.jpg", "evaluation_gap.png", "evaluation_gap_dark.png"]:
        print(f"{name}: {(out_dir / name).stat().st_size / 1e6:.2f} MB")
    print(f"crop row {row}, col {col}, {n} patch px")


if __name__ == "__main__":
    main(sys.argv[1:])
