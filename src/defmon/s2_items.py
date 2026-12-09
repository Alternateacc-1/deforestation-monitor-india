"""Sentinel-2 L2A items for one AOI and season, the same list for composites, estimates and labelling pages.

Earth Search, scene cloud < 40%, the AOI's S2 tile if set, and only items whose footprint holds the whole pixel
grid, so every pixel sees the same dates and strips from a neighbouring orbit are dropped.
"""

import re

from pystac import Item
from pystac_client import Client
from rasterio.warp import transform_bounds
from shapely.geometry import box, shape

STAC_URL = "https://earth-search.aws.element84.com/v1"
COLLECTION = "sentinel-2-c1-l2a"
MAX_CLOUD = 40  # scene-level cloud cover %, from item metadata


def grid_envelope(aoi: dict) -> list[float]:
    """Lat/lon box around the AOI's pixel grid (densified edges); AOIs without a grid use their bbox."""
    if "grid" not in aoi:
        return list(aoi["bbox"])
    g = aoi["grid"]
    right = g["left"] + g["res"] * g["width"]
    bottom = g["top"] - g["res"] * g["height"]
    return list(transform_bounds(g["crs"], "EPSG:4326", g["left"], bottom, right, g["top"], densify_pts=21))


def full_cover_items(aoi: dict, season_dates: list[str]) -> list[Item]:
    """Items of one season ([start, end] from aois.yaml) that cover the whole grid, sorted by time."""
    env = grid_envelope(aoi)
    query = {"eo:cloud_cover": {"lt": MAX_CLOUD}}
    if "s2_tile" in aoi:
        query["grid:code"] = {"eq": aoi["s2_tile"]}
    search = Client.open(STAC_URL).search(
        collections=[COLLECTION], bbox=env, datetime="/".join(season_dates), query=query
    )
    items = [it for it in search.items() if shape(it.geometry).contains(box(*env))]
    return sorted(items, key=lambda it: it.properties["datetime"])


def orbit(item: Item) -> int:
    """Relative orbit number from the product name, e.g. ..._N0511_R119_T44QPM_... -> 119."""
    return int(re.search(r"_R(\d{3})_", item.properties["s2:product_uri"]).group(1))


def download_settings(aoi):
    """The AOI settings that decide what is downloaded: pixel grid, search bbox and S2 tile."""
    return {k: aoi.get(k) for k in ["grid", "bbox", "s2_tile"]}


def item_record(item: Item) -> dict:
    """What a run records about one item: id, time, cloud cover, processing baseline and the STAC `updated` time."""
    return {
        "id": item.id,
        "datetime": item.properties["datetime"],
        "cloud_cover": item.properties["eo:cloud_cover"],
        "processing_baseline": item.properties["s2:processing_baseline"],
        "updated": item.properties["updated"],
    }
