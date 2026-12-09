"""Work folders and stage records of the yearly run.

Every stage writes into WORK_DIR/<aoi>/<year>/ (WORK_DIR defaults to <root>/work), year = the year of the "after"
season. Each stage also writes <stage>.json with the sha256 of its inputs, its parameters and the sha256 of its
outputs. A re-run skips a stage whose record still matches, and redoes it otherwise.
"""

import json
import os
from pathlib import Path

from defmon import seasons
from defmon.paths import ROOT
from defmon.predict import sha256


def work_dir(aoi: str, after: str) -> Path:
    """WORK_DIR/<aoi>/<year of the after season>, created if missing."""
    base = Path(os.environ.get("WORK_DIR") or ROOT / "work")
    folder = base / aoi / str(seasons.year(after))
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def check_pair(folder: Path, aoi: str, before: str, after: str) -> None:
    """Remember which season pair a folder is for, and refuse a different pair later."""
    seasons.year(before), seasons.year(after)  # format check
    if seasons.year(before) >= seasons.year(after):
        raise ValueError(f"before season {before} must be earlier than after season {after}")
    pair = {"aoi": aoi, "before": before, "after": after}
    path = folder / "pair.json"
    if path.is_file():
        old = json.loads(path.read_text())
        if old != pair:
            raise SystemExit(f"{folder} was made for {old}, not {pair}: use another WORK_DIR")
    else:
        path.write_text(json.dumps(pair, indent=1) + "\n")


def file_hashes(paths: dict[str, Path]) -> dict[str, str]:
    return {name: sha256(p) for name, p in sorted(paths.items())}


def up_to_date(record: Path, inputs: dict[str, Path], params: dict) -> bool:
    """True if `record` exists and its inputs, parameters and outputs still match the files on disk."""
    if not record.is_file():
        return False
    old = json.loads(record.read_text())
    if old["params"] != params or old["inputs"] != file_hashes(inputs):
        return False
    folder = record.parent
    for name, digest in old["outputs"].items():
        path = folder / name
        if not path.is_file() or sha256(path) != digest:
            return False
    return True


def write_record(record: Path, inputs: dict[str, Path], params: dict, outputs: list[Path]) -> None:
    """Write the stage record; outputs are files inside the record's folder (names kept relative to it)."""
    folder = record.parent
    out = {p.relative_to(folder).as_posix(): sha256(p) for p in sorted(outputs)}
    data = {"inputs": file_hashes(inputs), "params": params, "outputs": out}
    record.write_text(json.dumps(data, indent=1) + "\n")


def write_cog(path: Path, array, like: Path, nodata, overview_resampling: str) -> None:
    """Write a 1-band Cloud-Optimized GeoTIFF on the grid (CRS, transform) of the raster `like`.

    overview_resampling: "NEAREST" for classes (change, counts), "AVERAGE" for probabilities.
    """
    import rasterio

    with rasterio.open(like) as src:
        crs, transform = src.crs, src.transform
    profile = {
        "driver": "COG",
        "height": array.shape[0],
        "width": array.shape[1],
        "count": 1,
        "dtype": array.dtype,
        "crs": crs,
        "transform": transform,
        "nodata": nodata,
        "compress": "DEFLATE",
        "overview_resampling": overview_resampling,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array, 1)


# published files can be downloaded without a login from this address + /<tag>/<file>
RELEASES_URL = "https://github.com/Alternateacc-1/deforestation-monitor-india/releases/download"
