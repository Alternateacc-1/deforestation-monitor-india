"""Build a keyboard labelling page: an undated Esri view and Sentinel-2 chips per point.

F / N / U answers are saved in the browser and downloaded as CSV. Only point_id, lat and lon are read, never a key
file, so no stratum or label reaches the page.
"""

import base64
import io
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform

from defmon.paths import ROOT

AOI = "hasdeo"
SEASON = "t2"
# "recheck": 30 random points again (shuffled, point 1 left out) to measure the labeller's self-agreement.
# Earlier answers are never read here - only point ids come from the blind sheet.
MODE = sys.argv[1] if len(sys.argv) > 1 else "all"
if MODE == "rulecheck":
    AOI = "hasdeo_large"  # label rule check runs on the big grid
N_RECHECK = 30
RECHECK_SEED = 7
HALF = 20  # chip = 41 x 41 S2 pixels (410 m) around the point


if MODE == "points":
    # Generic page for any points CSV. Reads ONLY point_id, lat, lon from the CSV.
    # Per point: Esri view with the 10 m pixel (red, 4 x 4 sub-grid) and a 200 m square, a Google Earth link, and
    # every single S2 scene of t1 and t2 that fetch_composite.py uses for this AOI (s2_items.py: cloud < 40%, the AOI's
    # S2 tile, footprint contains the whole grid) as small chips, all with the same fixed ESA true-colour stretch (the
    # TCI "visual" asset). No label / model / DW / WorldCover / Hansen data.
    # Writes outputs/<csv name>_page.html (validation: next to the sheet); answers download as <csv name>_labelled.csv.
    # Season "both" (change points): two answers per point, t1 then t2, plus a "small clearing" tick (S key)
    # and the change protocol (loss = inside a cleared patch of about >= 1 ha, no Google Earth).
    # Validation of the pilot pair: "points <sheet> hasdeo_large both dj2025 dj2026 <runner folder>".
    import yaml
    from rasterio.windows import Window
    from shapely.geometry import Point, box, shape

    from defmon import bytecount, s2_items

    csv_path = Path(sys.argv[2])
    cfg = yaml.safe_load(open(ROOT / "configs" / "aois.yaml"))
    aoi = cfg["aois"][sys.argv[3]]
    label_season = sys.argv[4] if len(sys.argv) > 4 else "t2"
    both = label_season == "both"  # answers at t1 and t2
    pts = pd.read_csv(csv_path, usecols=["point_id", "lat", "lon"])  # nothing else is read
    seasons = cfg["dry_seasons"]
    names = {"t1": "Dec 2022 - Jan 2023", "t2": "Dec 2024 - Jan 2025"}  # the Phase 1 seasons
    t2_rule = "t1: use only the t1 Sentinel-2 scenes. t2: use the t2 Sentinel-2 scenes and the Esri view (no date, context only)."
    out_folder = ROOT / "outputs"
    # Hasdeo validation of the pilot pair: "... both dj2025 dj2026 <runner folder>". The two answers are
    # still called t1 / t2 on the page and in the CSV; their seasons come from the dj keys, the AOI from the
    # aois.yaml next to the code, and the scenes must be the ones the pilot maps were made from.
    keys = sys.argv[5:7] if len(sys.argv) > 5 else None
    if keys:
        from defmon import annual, validation
        from defmon.seasons import dates, year

        if not (both and len(sys.argv) == 8):
            raise SystemExit("usage: ... points <sheet> <aoi> both <before> <after> <runner folder>")
        manifest = validation.check_runner(sys.argv[7])[0]  # the pinned pilot, hash-checked
        aoi = annual.load_aoi(sys.argv[3])
        seasons = {"t1": dates(keys[0]), "t2": dates(keys[1])}
        names = {s: f"Dec {year(k) - 1} - Jan {year(k)}" for s, k in zip(["t1", "t2"], keys)}
        t2_rule = f"t1 ({names['t1']}): use only its Sentinel-2 scenes. t2: {validation.PAGE_TEXT_AFTER}"
        out_folder = csv_path.parent  # the page goes next to the sheet
    env = box(*s2_items.grid_envelope(aoi))
    assert all(env.contains(Point(p.lon, p.lat)) for p in pts.itertuples()), "a point is outside the AOI grid"
    CHIP_SCALE = 4  # each S2 pixel shown as 4 x 4 screen pixels -> 164 px chips

    def square_in(crs_, x, y, half):
        # square in a UTM crs, corners as [lat, lon] for Leaflet
        lon, lat = transform(
            crs_, "EPSG:4326", [x - half, x + half, x + half, x - half], [y - half, y - half, y + half, y + half]
        )
        return [[round(a, 7), round(b, 7)] for a, b in zip(lat, lon)]

    def subgrid(crs_, x, y):
        # 3 + 3 inner lines that cut the 10 m pixel into 4 x 4 cells of 2.5 m
        lines = []
        for k in [-2.5, 0, 2.5]:
            for xx, yy in [([x + k, x + k], [y - 5, y + 5]), ([x - 5, x + 5], [y + k, y + k])]:
                lon, lat = transform(crs_, "EPSG:4326", xx, yy)
                lines.append([[round(lat[0], 7), round(lon[0], 7)], [round(lat[1], 7), round(lon[1], 7)]])
        return lines

    points = {
        int(p.point_id): {"id": int(p.point_id), "lat": float(p.lat), "lon": float(p.lon), "t1": [], "t2": []}
        for p in pts.itertuples()
    }
    counter = bytecount.start()
    ceiling = aoi.get("chip_ceiling_mb")  # TCI ceiling per season from estimate_download.py (set for singrauli)
    items_of = {s: s2_items.full_cover_items(aoi, seasons[s]) for s in ["t1", "t2"]}  # same items as the composite
    if keys:
        # stop before any chip if a season's scenes are not the pilot's (e.g. a reprocessed item)
        for s, k in zip(["t1", "t2"], keys):
            found = [s2_items.item_record(it) for it in items_of[s]]
            if not validation.items_match(found, validation.pilot_items(k, manifest)):
                raise SystemExit(f"stop: the Sentinel-2 items of {k} differ from the pilot's; no chip downloaded")
        ceiling = {s: ceiling[k] for s, k in zip(["t1", "t2"], keys)}
    expected = 0.0  # ceiling of the items read so far, MB
    n_items = {}
    with rasterio.Env(CPL_DEBUG=True, GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        for s in ["t1", "t2"]:
            items = items_of[s]
            n_items[s] = len(items)
            for it in sorted(items, key=lambda it: it.datetime):
                foot = shape(it.geometry)
                inside = [p for p in pts.itertuples() if foot.contains(Point(p.lon, p.lat))]
                if not inside:
                    continue
                with rasterio.open(it.assets["visual"].href) as tci:  # all points of one scene while it is open
                    xs, ys = transform("EPSG:4326", tci.crs, [p.lon for p in inside], [p.lat for p in inside])
                    rc = [tci.index(x, y) for x, y in zip(xs, ys)]
                    # points of the same COG block one after the other, so each block is downloaded once
                    bh, bw = tci.block_shapes[0]
                    order = sorted(range(len(inside)), key=lambda k: (rc[k][0] // bh, rc[k][1] // bw))
                    for k in order:
                        p, (row, col) = inside[k], rc[k]
                        # plain read: a boundless read goes through a new VRT every time and does not reuse the
                        # blocks already downloaded. Our points are far from the tile edge, so the chip fits.
                        assert HALF <= row < tci.height - HALF and HALF <= col < tci.width - HALF, "chip off the file"
                        chip = tci.read(window=Window(col - HALF, row - HALF, 2 * HALF + 1, 2 * HALF + 1))
                        buf = io.BytesIO()
                        plt.imsave(buf, chip.transpose(1, 2, 0), format="png")
                        pt = points[int(p.point_id)]
                        pt[s].append(
                            {
                                "date": it.datetime.strftime("%Y-%m-%d"),
                                "cloud": round(it.properties["eo:cloud_cover"]),
                                "png": base64.b64encode(buf.getvalue()).decode(),
                            }
                        )
                        if "px" not in pt:  # pixel outline from the S2 pixel grid of the first scene
                            cx, cy = tci.xy(row, col)
                            pt["px"], pt["sq"], pt["grid"] = (
                                square_in(tci.crs, cx, cy, 5),
                                square_in(tci.crs, cx, cy, 100),
                                subgrid(tci.crs, cx, cy),
                            )
                if ceiling:
                    # same stop as fetch_composite.py: after each scene, stop if the download so far is more than
                    # 125% of the ceiling for the scenes read + 20 MB (ceiling per scene = season ceiling / items)
                    expected += ceiling[s] / len(items)
                    if counter.bytes / 1e6 > 1.25 * expected + 20:
                        raise SystemExit(
                            f"stop: chips downloaded {counter.bytes / 1e6:.0f} MB, more than 125% of the "
                            f"ceiling ({expected:.0f} MB) + 20 MB"
                        )
    print(
        f"S2 items (s2_items.py filter): t1 {n_items['t1']}, t2 {n_items['t2']}; chips t1 "
        f"{sum(len(p['t1']) for p in points.values())}, t2 {sum(len(p['t2']) for p in points.values())}"
    )
    print(f"downloaded {counter.bytes / 1e6:.1f} MB in {counter.requests} range requests (GDAL byte counter)")
    assert all("px" in p for p in points.values()), "a point is in no S2 scene"

    PANEL_ONE = """  <p><a id="ge" target="_blank">Google Earth (web) at this point</a> &nbsp; Coordinates for Google Earth Pro:
  <code id="coords"></code></p></div>
 <div class="help"><h3>Labelling protocol (fixed before labelling)</h3><ol>
  <li>Label the 10 m pixel (red box) as it is in __SEASON_NAME__ (__SEASON_DATES__).</li>
  <li>Dated imagery: open Google Earth Pro, paste the coordinates, use historical imagery (clock icon) and pick the
   image closest to __SEASON_NAME__ (Dec - Jan). Type that image's date in the box below.</li>
  <li>Grass and crops = non-forest.</li>
  <li>Forest only if tree crowns cover more than half of the 10 m pixel (more than 8 of the 16 small cells).</li>
  <li>If the dated image and the Sentinel-2 scenes disagree about timing (e.g. cleared in one, not in the other),
   trust the Sentinel-2 scenes of __SEASON_NAME__.</li>
  <li>Unsure is allowed and is counted - use it when you cannot tell.</li>
  <li>The Esri view has no date; use it for context only.</li></ol>
  <p>Google Earth image date: <input id="gedate" size="12" placeholder="YYYY-MM-DD"></p>
  <p>Your label for this point: <span id="mine">-</span></p>
  <p><button onclick="setLabel('forest')">F forest</button><button onclick="setLabel('non-forest')">N non-forest</button>
  <button onclick="setLabel('unsure')">U unsure</button><button onclick="back()">Backspace: back</button>
  <button onclick="download()">Download CSV</button></p>
"""  # the one-answer panel
    PANEL_BOTH = """  <p><a id="ge" hidden></a>Coordinates: <code id="coords"></code> (no Google Earth in this step)</p></div>
 <div class="help"><h3>Labelling protocol (fixed before labelling)</h3><ol>
  <li>Two answers per point for the 10 m pixel (red box): first t1 (__T1_NAME__), then t2 (__T2_NAME__).</li>
  <li>__T2_RULE__</li>
  <li>Forest only if tree crowns cover more than half of the 10 m pixel (more than 8 of the 16 small cells).
   Grass and crops = non-forest.</li>
  <li>Loss in this study = the pixel lies inside a patch of about 1 ha or more (about 100 x 100 m, half the yellow
   200 m square each way) that was forest at t1 and is cleared at t2.</li>
  <li>If the pixel was forest at t1 and is non-forest at t2 but the cleared patch is clearly smaller than about 1 ha,
   tick "small clearing" (S key). If you cannot judge the size, answer t2 unsure.</li>
  <li>Unsure is allowed and is counted - use it when you cannot tell.</li>
  <li>Judge each point on its own; do not compare coordinates between points.</li></ol>
  <p>Next answer: <b id="next">t1</b> &nbsp; Your answers: <span id="mine">-</span></p>
  <p><label><input type="checkbox" id="small" onclick="toggleSmall()"> small clearing (clearly &lt; ~1 ha)</label></p>
  <p><button onclick="setLabel('forest')">F forest</button><button onclick="setLabel('non-forest')">N non-forest</button>
  <button onclick="setLabel('unsure')">U unsure</button><button onclick="back()">Backspace: back</button>
  <button onclick="download()">Download CSV</button></p>
"""
    page = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>__TITLE__</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.css"
 integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=" crossorigin="anonymous">
<script src="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.js"
 integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=" crossorigin="anonymous"></script>
<style>
 body { font-family: sans-serif; margin: 16px; }
 .row { display: flex; gap: 16px; align-items: flex-start; }
 #map { width: 410px; height: 410px; }
 .strip { display: flex; gap: 6px; overflow-x: auto; padding-bottom: 6px; max-width: 1200px; }
 .chip { position: relative; width: 164px; flex: none; font-size: 11px; }
 .chip img { width: 164px; height: 164px; image-rendering: pixelated; display: block; }
 .box { position: absolute; border: 1px solid; box-sizing: border-box; pointer-events: none; }
 h3 { margin: 6px 0 4px; font-size: 14px; }
 #status { font-size: 18px; margin: 8px 0; }
 #mine { font-weight: bold; }
 button { font-size: 15px; margin-right: 6px; }
 .help { font-size: 13px; max-width: 760px; color: #222; }
 .help li { margin-bottom: 3px; }
</style></head><body>
<div id="status"></div>
<div class="row">
 <div><h3>Esri World Imagery (image date unknown, context only)</h3><div id="map"></div>
__PANEL__  <p>Labels save automatically in this browser; download the CSV when done.</p></div>
</div>
<h3>Sentinel-2 single scenes, t1 (__T1_NAME__), same stretch for all - scroll sideways</h3><div class="strip" id="t1"></div>
<h3>Sentinel-2 single scenes, t2 (__T2_NAME__), same stretch for all - scroll sideways</h3><div class="strip" id="t2"></div>
<p style="font-size:12px">Each chip is 410 m wide; red = the 10 m pixel, yellow = 200 m.</p>
<script>
const POINTS = __POINTS__;
const KEY = "__KEY__";
const BOTH = __BOTH__;  // two answers per point (t1, t2) and the small-clearing tick
let labels = JSON.parse(localStorage.getItem(KEY) || "{}");  // id -> {label, ge_date} or {t1, t2, small}
function done(id) { const l = labels[id] || {}; return BOTH ? !!(l.t1 && l.t2) : !!l.label; }
let i = POINTS.findIndex(p => !done(p.id));
if (i < 0) i = POINTS.length - 1;

const map = L.map("map", {zoomControl: true, attributionControl: true});
L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            {maxZoom: 21, maxNativeZoom: 18, attribution: "Esri World Imagery"}).addTo(map);  // past 18 = enlarged tiles
const sqLayer = L.polygon([[0, 0]], {color: "yellow", weight: 2, fill: false}).addTo(map);
const pxLayer = L.polygon([[0, 0]], {color: "red", weight: 2, fill: false}).addTo(map);
const gridLayer = L.layerGroup().addTo(map);

function strip(id, chips) {
  const el = document.getElementById(id);
  el.innerHTML = "";
  for (const c of chips) {
    el.insertAdjacentHTML("beforeend",
      `<div class="chip"><img src="data:image/png;base64,${c.png}">` +
      `<div class="box" style="left:42px;top:42px;width:80px;height:80px;border-color:yellow"></div>` +
      `<div class="box" style="left:80px;top:80px;width:4px;height:4px;border-color:red"></div>` +
      `${c.date}, scene cloud ${c.cloud}%</div>`);
  }
  if (!chips.length) el.textContent = "no scene";
}
function show() {
  const p = POINTS[i];
  sqLayer.setLatLngs(p.sq);
  pxLayer.setLatLngs(p.px);
  gridLayer.clearLayers();
  for (const line of p.grid) L.polyline(line, {color: "red", weight: 1, opacity: 0.8}).addTo(gridLayer);
  map.fitBounds(sqLayer.getBounds(), {padding: [100, 100]});
  document.getElementById("ge").href = `https://earth.google.com/web/@${p.lat},${p.lon},0a,300d,35y,0h,0t,0r`;
  document.getElementById("coords").textContent = `${p.lat}, ${p.lon}`;
  strip("t1", p.t1);
  strip("t2", p.t2);
  const nDone = POINTS.filter(q => done(q.id)).length;
  document.getElementById("status").textContent = `Point ${i + 1} of ${POINTS.length}   -   labelled ${nDone} / ${POINTS.length}` +
    (nDone === POINTS.length ? "   -   all done, download the CSV" : "");
  const l = labels[p.id] || {};
  if (BOTH) {
    document.getElementById("mine").textContent = `t1: ${l.t1 || "-"}   t2: ${l.t2 || "-"}`;
    document.getElementById("small").checked = !!l.small;
    document.getElementById("next").textContent = !l.t1 ? "t1" : !l.t2 ? "t2" : "done";
  } else {
    document.getElementById("mine").textContent = l.label || "-";
    document.getElementById("gedate").value = l.ge_date || "";
  }
}
function save() { localStorage.setItem(KEY, JSON.stringify(labels)); }
if (!BOTH) document.getElementById("gedate").addEventListener("change", e => {
  const id = POINTS[i].id;
  labels[id] = Object.assign(labels[id] || {}, {ge_date: e.target.value}); save();
});
function setLabel(v) {
  const id = POINTS[i].id;
  if (BOTH) {
    // first answer = t1, second = t2; after the t2 answer go to the next point
    const l = labels[id] || {};
    if (!l.t1) { labels[id] = Object.assign(l, {t1: v}); save(); show(); return; }
    labels[id] = Object.assign(l, {t2: v});
  } else {
    labels[id] = Object.assign(labels[id] || {}, {label: v});
  }
  save();
  if (i < POINTS.length - 1) i++;
  show();
}
function toggleSmall() {
  const id = POINTS[i].id;
  labels[id] = Object.assign(labels[id] || {}, {small: !(labels[id] && labels[id].small)}); save();
  show();
}
function back() {
  // "both": a half-answered point (t1 only) is cleared first, without going back
  const cur = POINTS[i].id;
  if (BOTH && labels[cur] && labels[cur].t1 && !labels[cur].t2) { delete labels[cur]; save(); show(); return; }
  if (i > 0) i--;
  delete labels[POINTS[i].id]; save();
  show();
}
function download() {
  let csv = BOTH ? "point_id,lat,lon,my_label_t1,my_label_t2,small_clearing\\n" : "point_id,lat,lon,my_label,ge_image_date\\n";
  for (const p of POINTS) {
    const l = labels[p.id] || {};
    csv += BOTH ? `${p.id},${p.lat},${p.lon},${l.t1 || ""},${l.t2 || ""},${l.small ? 1 : ""}\\n`
                : `${p.id},${p.lat},${p.lon},${l.label || ""},${l.ge_date || ""}\\n`;
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], {type: "text/csv"}));
  a.download = "__CSV__";
  a.click();
}
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT") return;  // typing the date must not label the point
  const k = e.key.toLowerCase();
  if (k === "f") setLabel("forest");
  else if (k === "n") setLabel("non-forest");
  else if (k === "u") setLabel("unsure");
  else if (k === "s" && BOTH) toggleSmall();
  else if (e.key === "Backspace") { e.preventDefault(); back(); }
});
show();
</script></body></html>
"""
    if both:
        panel = PANEL_BOTH
        season_dates = " and ".join(f"{s} " + " to ".join(seasons[s]) for s in ["t1", "t2"])
    else:
        panel = PANEL_ONE
        season_dates = " to ".join(seasons[label_season])
    stem = csv_path.stem
    out = out_folder / f"{stem}_page.html"
    page = (
        page.replace("__PANEL__", panel)
        .replace("__T1_NAME__", names["t1"])
        .replace("__T2_NAME__", names["t2"])
        .replace("__T2_RULE__", t2_rule)
        .replace("__BOTH__", "true" if both else "false")
        .replace("__TITLE__", f"Labelling: {stem}")
        .replace("__KEY__", f"points_{stem}_v1")
        .replace("__SEASON_NAME__", label_season)
        .replace("__SEASON_DATES__", season_dates)
        .replace("__CSV__", f"{stem}_labelled.csv")
        .replace("__POINTS__", json.dumps(list(points.values())))
    )
    out.write_text(page, encoding="utf-8")
    print(f"{len(points)} points -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    sys.exit()

if MODE == "rulecheck":
    pts = pd.read_csv(ROOT / "outputs" / f"{AOI}_{SEASON}_rulecheck_to_label.csv")  # already shuffled
    name, title = "rulecheck", "Hasdeo t2 label rule check (60 points)"
else:
    pts = pd.read_csv(ROOT / "outputs" / f"{AOI}_{SEASON}_checkpoints_to_label.csv")
if MODE == "recheck":
    pool = pts[pts.point_id != 1]  # point 1 was seen before labelling, so it is not blind
    pts = pool.sample(n=N_RECHECK, random_state=RECHECK_SEED).reset_index(drop=True)  # random order
    name, title = "recheck", "Hasdeo t2 re-check (30 points)"
elif MODE != "rulecheck":
    name, title = "checkpoints", "Hasdeo t2 hand check"
src = rasterio.open(ROOT / "data" / f"{AOI}_{SEASON}_composite.tif")
rgb = src.read([3, 2, 1])  # bands are blue, green, red -> red, green, blue
crs = src.crs

xs, ys = transform("EPSG:4326", crs, pts["lon"].tolist(), pts["lat"].tolist())


def square(x, y, half):
    # square in UTM, corners as [lat, lon] for Leaflet
    lon, lat = transform(
        crs, "EPSG:4326", [x - half, x + half, x + half, x - half], [y - half, y - half, y + half, y + half]
    )
    return [[round(a, 7), round(b, 7)] for a, b in zip(lat, lon)]


points = []
for p, x, y in zip(pts.itertuples(), xs, ys):
    row, col = src.index(x, y)
    # chip, padded with black where it runs off the grid
    chip = np.zeros((3, 2 * HALF + 1, 2 * HALF + 1), dtype="float32")
    r0, c0 = row - HALF, col - HALF
    rr0, cc0 = max(r0, 0), max(c0, 0)
    rr1, cc1 = min(row + HALF + 1, src.height), min(col + HALF + 1, src.width)
    chip[:, rr0 - r0 : rr1 - r0, cc0 - c0 : cc1 - c0] = rgb[:, rr0:rr1, cc0:cc1]
    img = np.nan_to_num(np.clip(chip.transpose(1, 2, 0) / 0.3, 0, 1), nan=0)  # same stretch as the true colour PNG
    buf = io.BytesIO()
    plt.imsave(buf, img, format="png")
    # pixel centre in UTM, so the boxes sit exactly on the 10 m pixel
    cx, cy = src.xy(row, col)
    points.append(
        {
            "id": int(p.point_id),
            "lat": float(p.lat),
            "lon": float(p.lon),
            "chip": base64.b64encode(buf.getvalue()).decode(),
            "px": square(cx, cy, 5),
            "sq": square(cx, cy, 100),
        }
    )

page = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>__TITLE__</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.css"
 integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=" crossorigin="anonymous">
<script src="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.js"
 integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=" crossorigin="anonymous"></script>
<style>
 body { font-family: sans-serif; margin: 16px; }
 .row { display: flex; gap: 16px; align-items: flex-start; }
 #map { width: 410px; height: 410px; }
 .chip { position: relative; width: 410px; height: 410px; }
 .chip img { width: 410px; height: 410px; image-rendering: pixelated; }
 .box { position: absolute; border: 2px solid; box-sizing: border-box; pointer-events: none; }
 h3 { margin: 4px 0; font-size: 14px; }
 #status { font-size: 18px; margin: 8px 0; }
 #mine { font-weight: bold; }
 button { font-size: 15px; margin-right: 6px; }
 .help { font-size: 13px; max-width: 840px; color: #333; }
</style></head><body>
<div id="status"></div>
<div class="row">
 <div><h3>Esri World Imagery (image date unknown)</h3><div id="map"></div></div>
 <div><h3>Sentinel-2 t2 composite, Dec 2024 - Jan 2025 (labels are for this)</h3>
  <div class="chip"><img id="chip">
   <div class="box" style="left:105px;top:105px;width:200px;height:200px;border-color:yellow"></div>
   <div class="box" style="left:200px;top:200px;width:10px;height:10px;border-color:red"></div>
  </div></div>
</div>
<p>Your label for this point: <span id="mine">-</span></p>
<p><button onclick="setLabel('forest')">F forest</button><button onclick="setLabel('non-forest')">N non-forest</button>
<button onclick="setLabel('unsure')">U unsure</button><button onclick="back()">Backspace: back</button>
<button onclick="download()">Download CSV</button></p>
<div class="help">
<b>Label the 10 m pixel (small red box)</b>; the yellow box is 200 m, for context.<br>
<b>F forest</b> = tree canopy over most of the pixel (open dry forest counts).
<b>N non-forest</b> = no trees, or only a few scattered trees.
<b>U unsure</b> = can't tell, or the Esri image clearly differs from the S2 composite (e.g. mine edge, pit grown).<br>
The Esri image date is unknown and may not match Dec 2024 - Jan 2025 (and may be leaf-on). When they disagree, go by the
S2 chip or mark unsure. Labels save automatically in this browser; download the CSV when done (or any time).
</div>
<script>
const POINTS = __POINTS__;
const KEY = "__KEY__";
const SHOW_ID = __SHOWID__;  // hidden in the re-check, so the id does not jog the memory
let labels = JSON.parse(localStorage.getItem(KEY) || "{}");
let i = POINTS.findIndex(p => !labels[p.id]);
if (i < 0) i = POINTS.length - 1;

const map = L.map("map", {zoomControl: true, attributionControl: true});
L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            {maxZoom: 19, attribution: "Esri World Imagery"}).addTo(map);
const sqLayer = L.polygon([[0, 0]], {color: "yellow", weight: 2, fill: false}).addTo(map);
const pxLayer = L.polygon([[0, 0]], {color: "red", weight: 2, fill: false}).addTo(map);

function show() {
  const p = POINTS[i];
  sqLayer.setLatLngs(p.sq);
  pxLayer.setLatLngs(p.px);
  map.fitBounds(sqLayer.getBounds(), {padding: [100, 100]});
  document.getElementById("chip").src = "data:image/png;base64," + p.chip;
  const done = POINTS.filter(q => labels[q.id]).length;
  document.getElementById("status").textContent =
    (SHOW_ID ? `Point ${p.id}  ` : "") + `(${i + 1} of ${POINTS.length})   -   labelled ${done} / ${POINTS.length}` +
    (done === POINTS.length ? "   -   all done, download the CSV" : "");
  document.getElementById("mine").textContent = labels[p.id] || "-";
}
function save() { localStorage.setItem(KEY, JSON.stringify(labels)); }
function setLabel(v) {
  labels[POINTS[i].id] = v; save();
  if (i < POINTS.length - 1) i++;
  show();
}
function back() {
  if (i > 0) i--;
  delete labels[POINTS[i].id]; save();
  show();
}
function download() {
  let csv = "point_id,lat,lon,my_label\\n";
  for (const p of POINTS) csv += `${p.id},${p.lat},${p.lon},${labels[p.id] || ""}\\n`;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], {type: "text/csv"}));
  a.download = "__CSV__";
  a.click();
}
document.addEventListener("keydown", e => {
  const k = e.key.toLowerCase();
  if (k === "f") setLabel("forest");
  else if (k === "n") setLabel("non-forest");
  else if (k === "u") setLabel("unsure");
  else if (e.key === "Backspace") { e.preventDefault(); back(); }
});
show();
</script></body></html>
"""
out = ROOT / "outputs" / (f"{AOI}_{SEASON}_labelling.html" if MODE == "all" else f"{AOI}_{SEASON}_{MODE}.html")
# separate save slot per mode
store_key = {
    "all": "hasdeo_t2_handcheck_v1",
    "recheck": "hasdeo_t2_recheck_v1",
    "rulecheck": "hasdeo_large_t2_rulecheck_v1",
}[MODE]
hide_id = MODE in ["recheck", "rulecheck"]  # ids hidden so they don't jog the memory
page = (
    page.replace("__TITLE__", title)
    .replace("__KEY__", store_key)
    .replace("__CSV__", f"{AOI}_{SEASON}_{name}_labelled.csv")
    .replace("__SHOWID__", "false" if hide_id else "true")
    .replace("__POINTS__", json.dumps(points))
)
out.write_text(page, encoding="utf-8")
print(f"{len(points)} points -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
