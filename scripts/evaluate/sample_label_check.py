"""Hand-check sample on the t2 labels: 100 forest, 100 non-forest and 30 ignore pixels, >= 100 m apart."""

import folium
import numpy as np
import pandas as pd
import rioxarray
from rasterio.warp import transform

from defmon.paths import ROOT

AOI = "hasdeo"
SEASON = "t2"
SEED = 42
N_PER_CLASS = {1: 100, 0: 100, 255: 30}  # forest, non-forest, ignore
MIN_DIST = 100  # metres between any two points
BOX_HALF = 100  # 200 m square around each point

# drawn from the first-rule labels (build_labels.py --rule v1), as the published key was
lab_da = rioxarray.open_rasterio(ROOT / "data" / f"{AOI}_{SEASON}_labels_v1.tif")
label = lab_da.values[0]
dw = rioxarray.open_rasterio(ROOT / "data" / f"{AOI}_{SEASON}_dw_trees.tif").values[0]
wc = rioxarray.open_rasterio(ROOT / "data" / f"{AOI}_worldcover2021.tif").values[0]
xs, ys = lab_da.x.values, lab_da.y.values  # pixel centres in UTM 44N
crs = lab_da.rio.crs

rng = np.random.default_rng(SEED)
picked = []  # (row, col, label)
picked_xy = np.empty((0, 2))
for cls, n in N_PER_CLASS.items():
    rows, cols = np.nonzero(label == cls)
    order = rng.permutation(len(rows))
    got = 0
    for i in order:
        r, c = rows[i], cols[i]
        xy = np.array([xs[c], ys[r]])
        # skip if closer than MIN_DIST to any point we already have (any class)
        if len(picked_xy) and np.min(np.hypot(*(picked_xy - xy).T)) < MIN_DIST:
            continue
        picked.append((r, c, cls))
        picked_xy = np.vstack([picked_xy, xy])
        got += 1
        if got == n:
            break
    print(f"class {cls}: {got} points")

df = pd.DataFrame(picked, columns=["row", "col", "label"])
df["x"] = xs[df["col"]]
df["y"] = ys[df["row"]]
df["lon"], df["lat"] = transform(crs, "EPSG:4326", df["x"].tolist(), df["y"].tolist())
df["dw_trees"] = dw[df["row"], df["col"]].round(3)
df["worldcover"] = wc[df["row"], df["col"]]
# shuffle so the point id says nothing about the class
df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
df.insert(0, "point_id", np.arange(1, len(df) + 1))
df["lat"] = df["lat"].round(6)
df["lon"] = df["lon"].round(6)

key_path = ROOT / "data" / f"{AOI}_{SEASON}_checkpoints_key.csv"
df.to_csv(key_path, index=False)
blind = df[["point_id", "lat", "lon"]].copy()
blind["my_label"] = ""  # forest / non-forest / unsure
blind_path = ROOT / "outputs" / f"{AOI}_{SEASON}_checkpoints_to_label.csv"
blind.to_csv(blind_path, index=False)


def square_latlon(x, y, half):
    # square in UTM, corners converted to lat/lon for folium
    cx = [x - half, x + half, x + half, x - half]
    cy = [y - half, y - half, y + half, y + half]
    lon, lat = transform(crs, "EPSG:4326", cx, cy)
    return list(zip(lat, lon))


# map: Esri satellite base (date unknown), t2 composite as an optional overlay, no labels shown
m = folium.Map(location=[df["lat"].mean(), df["lon"].mean()], zoom_start=14, max_zoom=19)
folium.TileLayer(
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attr="Esri World Imagery",
    name="Esri satellite (date unknown)",
    max_zoom=19,
).add_to(m)

comp = rioxarray.open_rasterio(ROOT / "data" / f"{AOI}_{SEASON}_composite.tif")
rgb = comp.isel(band=[2, 1, 0]).rio.reproject("EPSG:4326")  # bands are blue, green, red -> take red, green, blue
img = np.nan_to_num(np.clip(rgb.values.transpose(1, 2, 0) / 0.3, 0, 1), nan=0)
left, bottom, right, top = rgb.rio.bounds()
folium.raster_layers.ImageOverlay(
    img,
    bounds=[[bottom, left], [top, right]],
    opacity=1,
    name="S2 t2 composite (Dec 2024 - Jan 2025)",
    show=False,
).add_to(m)

pts = folium.FeatureGroup(name="check points").add_to(m)
for p in df.itertuples():
    folium.Polygon(square_latlon(p.x, p.y, BOX_HALF), color="yellow", weight=1, fill=False).add_to(pts)
    folium.Polygon(square_latlon(p.x, p.y, 5), color="red", weight=1, fill=False).add_to(pts)  # the 10 m pixel
    folium.CircleMarker(
        [p.lat, p.lon], radius=4, color="red", fill=True, fill_opacity=0.8, popup=f"point {p.point_id}"
    ).add_to(pts)
folium.LayerControl().add_to(m)

# short instructions on the map
rule = """<div style="position: fixed; bottom: 20px; left: 20px; z-index: 9999; background: white;
padding: 8px; font-size: 13px; max-width: 360px; border: 1px solid grey;">
<b>Label the 10 m pixel (small red box)</b>, yellow box = 200 m for context.<br>
forest = tree canopy over most of the pixel (open dry forest counts)<br>
non-forest = no trees / only a few scattered trees<br>
unsure = can't tell, or the base map looks different from the S2 composite (e.g. mine edge)<br>
Base map date is unknown - toggle the S2 t2 layer (top right) to compare.</div>"""
m.get_root().html.add_child(folium.Element(rule))
html_path = ROOT / "outputs" / f"{AOI}_{SEASON}_checkpoints.html"
m.save(html_path)

print(f"total {len(df)} points, min distance {MIN_DIST} m, seed {SEED}")
print(f"  key (has labels, don't open): {key_path}")
print(f"  fill in: {blind_path}")
print(f"  map: {html_path}")
