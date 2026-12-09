"""Download estimate for an AOI from metadata only (STAC search and COG block indexes), before any pixel is fetched.

Prints the per-asset MB for estimate_mb in aois.yaml (fetch_composite.py stops at 125% of it) and the TCI ceiling
of a labelling page.
"""

import math
import sys

import rasterio
import yaml
from rasterio.windows import from_bounds

from defmon import bytecount, s2_items
from defmon.paths import ROOT

AOI = sys.argv[1]
ASSETS = ["scl", "blue", "green", "red", "nir", "swir16", "swir22"]  # same order as fetch_composite.py reads them

cfg = yaml.safe_load(open(ROOT / "configs" / "aois.yaml"))
aoi = cfg["aois"][AOI]
g = aoi["grid"]
left, top = g["left"], g["top"]
right, bottom = left + g["res"] * g["width"], top - g["res"] * g["height"]

counter = bytecount.start()
with rasterio.Env(CPL_DEBUG=True, GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
    for season in ["t1", "t2"]:
        items = s2_items.full_cover_items(aoi, cfg["dry_seasons"][season])
        mb = {a: 0.0 for a in ASSETS + ["visual"]}
        blocks = {}
        for it in items:
            for a in ASSETS + ["visual"]:
                before = counter.bytes
                with rasterio.open(it.assets[a].href) as src:
                    assert src.crs.to_string() == g["crs"], f"{it.id} {a} is in {src.crs}"
                    win = from_bounds(left, bottom, right, top, src.transform)
                    bh, bw = src.block_shapes[0]
                    # first and last block row / col that the grid touches
                    r0 = int(win.row_off // bh)
                    r1 = min(math.ceil((win.row_off + win.height) / bh), math.ceil(src.height / bh)) - 1
                    c0 = int(win.col_off // bw)
                    c1 = min(math.ceil((win.col_off + win.width) / bw), math.ceil(src.width / bw)) - 1
                    if a == "visual":  # pixel-interleaved, so block_size of band 1 is the whole RGB block
                        assert src.interleaving.name == "pixel", src.interleaving
                    header = counter.bytes - before  # bytes read to open the file
                    mb[a] += (
                        header + sum(src.block_size(1, i, j) for i in range(r0, r1 + 1) for j in range(c0, c1 + 1))
                    ) / 1e6
                    blocks[a] = (r1 - r0 + 1) * (c1 - c0 + 1)
        print(f"{season}: {len(items)} items covering the grid, orbits {sorted({s2_items.orbit(it) for it in items})}")
        print("  blocks per item: " + ", ".join(f"{a} {n}" for a, n in blocks.items()))
        print(
            f"  composite: {sum(mb[a] for a in ASSETS):.0f} MB   estimate_mb for aois.yaml: "
            + "{"
            + ", ".join(f"{a}: {mb[a]:.1f}" for a in ASSETS)
            + "}"
        )
        print(f"  labelling page TCI ceiling (every block): {mb['visual']:.0f} MB")
print(f"metadata read for this estimate: {counter.bytes / 1e6:.1f} MB in {counter.requests} requests")
