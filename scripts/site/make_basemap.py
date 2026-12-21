"""Make the site's pictures of the ground from the three released composites and the elevation tile (run by hand).

Usage: python scripts/site/make_basemap.py <folder with the composites> <Copernicus DEM tile>
Display only, under the pre-registration entry of 2026-12-21 (docs/PREREGISTRATION.md): every input is checked by
sha256 first and the script stops if one differs. The pictures are lossy copies for viewing; the released files stay the
data. One fixed contrast and colour setting per region and version, the same for every season. No model is run and
nothing is measured. Missing pixels stay empty (transparent).

Writes site/basemap/:
  <region>_<season>/<z>/<x>/<y>.webp   natural colour, 512 px web map tiles
  relief/<z>/<x>/<y>.webp              height above BASE_M in terrarium code; as measured inside the mapped area, sloped
                                       down to zero just outside it, so that the area stands on a flat sheet
  still_<season>.webp                  the whole Hasdeo area in one picture, for browsers that cannot draw the map
  sheet_<season>[_nir].webp            one square of 320 x 320 composite pixels, natural and near-infrared false colour
  basemap.json, SHA256SUMS
"""

import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds

OUT = Path(__file__).resolve().parents[2] / "site" / "basemap"
COMPOSITES = {  # (region, season) -> (file name, sha256), as listed in the pre-registration entry
    ("hasdeo", "dj2025"): (
        "hasdeo_large_t2_composite.tif",
        "0538d8a30a07c8d5fd46b69ee8d720c573f9cfeb84cb1778505975015d0d4a50",
    ),
    ("hasdeo", "dj2026"): (
        "hasdeo_large_dj2026_composite.tif",
        "14ab462880e7ffbfefcd46f2b50182b83094749991da368e74a6de0084e4c063",
    ),
    ("singrauli", "dj2025"): (
        "singrauli_t2_composite.tif",
        "472a0ddb613bb24cb08f1762320bc0dfceed7ee1eefeaf87ae84e5c0a58e3271",
    ),
}
DEM = (
    "Copernicus_DSM_COG_10_N22_00_E082_00_DEM.tif",
    "4b5cd77e76e3248ad948fa4a6a2d0e5fa379573af7ca22cf79dbecac22c50694",
)
# bands shown as red, green and blue light; near-infrared goes to green, so that forest is bright green and not red
BANDS = {"natural": ("red", "green", "blue"), "nir": ("red", "nir", "green")}
# reflectance shown as black and as white for each band, then one curve (shoulder, gamma) and one colour strength
NATURAL = {"black": [0.025, 0.0285, 0.0205], "white": [0.27, 0.21, 0.185], "curve": [2.2, 0.62, 0.95]}
TONE = {
    ("hasdeo", "natural"): NATURAL,
    ("singrauli", "natural"): NATURAL,
    ("hasdeo", "nir"): {"black": [0.02, 0.06, 0.029], "white": [0.30, 0.46, 0.24], "curve": [1.4, 0.8, 0.85]},
}
ZOOMS = {
    "hasdeo": (5, 13),
    "singrauli": (5, 11),
}  # at zoom 13 one tile pixel is 8.8 m of ground, one composite pixel 10 m
RELIEF_ZOOMS = (7, 11)
TILE = 512
R = 20037508.342789244  # half the width of the web map, m
BASE_M = 430  # height that lies level with the flat sheet around the area
SLOPE_M = 2500  # width of the slope outside the area, web map metres
SHEET = (1340, 1450, 320)  # first column, first row and side of the square, composite pixels


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def colour(bands, tone):
    """Reflectance (3, h, w) to 8-bit colour (h, w, 3)."""
    black, white = (np.array(tone[k])[:, None, None] for k in ("black", "white"))
    shoulder, gamma, strength = tone["curve"]
    x = np.clip((np.nan_to_num(bands) - black) / (white - black), 0, 1)
    y = ((1 - np.exp(-shoulder * x)) / (1 - math.exp(-shoulder))) ** gamma
    grey = y.mean(axis=0, keepdims=True)
    return np.round(np.clip(grey + (y - grey) * strength, 0, 1) * 255).astype("uint8").transpose(1, 2, 0)


def picture(bands, tone):
    alpha = np.where(np.isnan(bands).any(axis=0), 0, 255).astype("uint8")
    return np.dstack([colour(bands, tone), alpha])


def tile_grid(bounds, zoom):
    """First and last tile (x0, y0, x1, y1) that touch the bounds (west, south, east, north in web map metres)."""
    side = 2 * R / 2**zoom
    west, south, east, north = bounds
    return tuple(int(v // side) for v in (west + R, R - north, east + R, R - south))


def warp(data, src, grid, zoom, resampling):
    x0, y0, x1, y1 = grid
    side = 2 * R / 2**zoom
    out = np.full((len(data), (y1 - y0 + 1) * TILE, (x1 - x0 + 1) * TILE), np.nan, "float32")
    to = from_origin(x0 * side - R, R - y0 * side, side / TILE, side / TILE)
    reproject(
        data,
        out,
        src_transform=src.transform,
        src_crs=src.crs,
        src_nodata=np.nan,
        dst_transform=to,
        dst_crs="EPSG:3857",
        dst_nodata=np.nan,
        resampling=resampling,
        num_threads=4,
    )
    return out


def save_tiles(pixels, grid, zoom, folder, **how):
    x0, y0, x1, y1 = grid
    for x in range(x0, x1 + 1):
        for y in range(y0, y1 + 1):
            r, c = (y - y0) * TILE, (x - x0) * TILE
            part = pixels[r : r + TILE, c : c + TILE]
            if part.shape[2] == 4 and not part[..., 3].any():
                continue
            path = folder / str(zoom) / str(x) / f"{y}.webp"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(part).save(path, method=6, **how)


def region_tiles(region, season, path):
    with rasterio.open(path) as src:
        order = [src.descriptions.index(b) + 1 for b in BANDS["natural"]]
        data = src.read(order)
        bounds = transform_bounds(src.crs, "EPSG:3857", *src.bounds)
        first, last = ZOOMS[region]
        for zoom in range(first, last + 1):
            grid = tile_grid(bounds, zoom)
            fine = zoom == last and region == "hasdeo"
            bands = warp(data, src, grid, zoom, Resampling.bilinear if zoom >= 13 else Resampling.average)
            pixels = picture(bands, TONE[region, "natural"])
            save_tiles(pixels, grid, zoom, OUT / f"{region}_{season}", quality=82 if fine else 76)
            if region == "hasdeo" and zoom == 12:
                save_still(pixels, bounds, grid, zoom, season)
        if region == "hasdeo":
            save_sheets(src, season)
    return bounds


def save_still(pixels, bounds, grid, zoom, season):
    side = 2 * R / 2**zoom / TILE
    left, top = grid[0] * TILE * side - R, R - grid[1] * TILE * side
    west, south, east, north = bounds
    r0, r1, c0, c1 = ((top - north) / side, (top - south) / side, (west - left) / side, (east - left) / side)
    r0, r1, c0, c1 = (round(v) for v in (r0, r1, c0, c1))
    Image.fromarray(pixels[r0:r1, c0:c1]).save(OUT / f"still_{season}.webp", quality=72, method=6)


def save_sheets(src, season):
    col, row, side = SHEET
    window = ((row, row + side), (col, col + side))
    for version, suffix in (("natural", ""), ("nir", "_nir")):
        order = [src.descriptions.index(b) + 1 for b in BANDS[version]]
        pixels = colour(src.read(order, window=window), TONE["hasdeo", version])
        Image.fromarray(pixels).save(OUT / f"sheet_{season}{suffix}.webp", quality=86, method=6)


def relief(path, bounds):
    """Height above BASE_M, sloped to zero outside the area, as terrarium tiles (metres + 32768 in red and green)."""
    west, south, east, north = bounds
    with rasterio.open(path) as src:
        height = src.read(1).astype("float32")[None]
        for zoom in range(RELIEF_ZOOMS[0], RELIEF_ZOOMS[1] + 1):
            grid = tile_grid((west - SLOPE_M, south - SLOPE_M, east + SLOPE_M, north + SLOPE_M), zoom)
            z = np.nan_to_num(warp(height, src, grid, zoom, Resampling.bilinear)[0], nan=BASE_M) - BASE_M
            side = 2 * R / 2**zoom / TILE
            x = (np.arange(z.shape[1]) + 0.5) * side + grid[0] * TILE * side - R
            y = R - (np.arange(z.shape[0]) + 0.5) * side - grid[1] * TILE * side
            dx = np.maximum(np.maximum(west - x, x - east), 0)[None, :]
            dy = np.maximum(np.maximum(south - y, y - north), 0)[:, None]
            t = np.clip(1 - np.hypot(dx, dy) / SLOPE_M, 0, 1)
            v = np.round((z * t * t * (3 - 2 * t) + 32768) * 256).astype("int64")
            code = np.dstack([v >> 16, (v >> 8) & 255, np.zeros_like(v)]).astype("uint8")
            save_tiles(code, grid, zoom, OUT / "relief", lossless=True, quality=100)


def main(folder, dem):
    paths = {k: Path(folder) / name for k, (name, _) in COMPOSITES.items()}
    for key, (name, digest) in COMPOSITES.items():
        if sha256(paths[key]) != digest:
            raise SystemExit(f"stop: {paths[key]} is not the released {name}")
    if sha256(dem) != DEM[1]:
        raise SystemExit(f"stop: {dem} is not {DEM[0]}")
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    bounds = {region: region_tiles(region, season, paths[region, season]) for region, season in COMPOSITES}
    relief(dem, bounds["hasdeo"])
    with rasterio.open(paths["hasdeo", "dj2026"]) as src:
        col, row, side = SHEET
        centre = src.xy(row + side // 2, col + side // 2)
        lon, lat = (v[0] for v in rasterio.warp.transform(src.crs, "EPSG:4326", [centre[0]], [centre[1]]))
    info = {
        "bounds": {k: [round(v, 6) for v in transform_bounds("EPSG:3857", "EPSG:4326", *b)] for k, b in bounds.items()},
        "zooms": ZOOMS,
        "relief_zooms": RELIEF_ZOOMS,
        "sheet": {"size_px": side, "centre": [round(lon, 6), round(lat, 6)], "centre_pixel": [side // 2, side // 2]},
        "tone": {" ".join(k): v for k, v in TONE.items()},
        "sources": {f"{r}_{s}": {"file": n, "sha256": d} for (r, s), (n, d) in COMPOSITES.items()},
        "elevation": {"file": DEM[0], "sha256": DEM[1], "base_m": BASE_M},
    }
    (OUT / "basemap.json").write_text(json.dumps(info, indent=1) + "\n", newline="\n")
    files = sorted(p.relative_to(OUT).as_posix() for p in OUT.rglob("*") if p.is_file())
    (OUT / "SHA256SUMS").write_text("".join(f"{sha256(OUT / n)}  {n}\n" for n in files), newline="\n")
    print(len(files), "files,", round(sum((OUT / n).stat().st_size for n in files) / 1e6, 2), "MB")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: make_basemap.py <folder with the composites> <Copernicus DEM tile>")
    main(sys.argv[1], sys.argv[2])
