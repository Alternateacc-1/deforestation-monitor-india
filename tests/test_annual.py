"""Stages of the yearly run on synthetic data: before composite, prediction, change, patches, release folder."""

import importlib.util
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import rasterio
from affine import Affine
from shapely.geometry import shape

from defmon import annual
from defmon import predict as P

REPO = Path(__file__).resolve().parents[1]
AOI, BEFORE, AFTER = "hasdeo_large", "dj2025", "dj2026"
TRANSFORM = Affine(10, 0, 672070, 0, -10, 2540810)
SIZE = 256


def load_script(rel_path):
    spec = importlib.util.spec_from_file_location(Path(rel_path).stem, REPO / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_tif(path, data, nodata):
    data = data if data.ndim == 3 else data[None]
    profile = {"driver": "COG", "height": data.shape[1], "width": data.shape[2], "count": data.shape[0]}
    profile.update(dtype=data.dtype, crs="EPSG:32644", transform=TRANSFORM, nodata=nodata)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
        if data.shape[0] == 6:
            dst.descriptions = tuple(P.FILE_BANDS)


@pytest.fixture
def work(tmp_path, monkeypatch, no_network):
    """A work folder with two synthetic composites; the after one has no valid data at (100, 100)."""
    monkeypatch.setenv("WORK_DIR", str(tmp_path))
    folder = annual.work_dir(AOI, AFTER)
    rng = np.random.default_rng(3)
    for season in [BEFORE, AFTER]:
        bands = rng.uniform(0.02, 0.3, (6, SIZE, SIZE)).astype("float32")
        if season == AFTER:
            bands[:, 100, 100] = np.nan
        write_tif(folder / f"{AOI}_{season}_composite.tif", bands, np.nan)
    return folder


def write_probs(folder):
    """Stand-in for the prediction stage: forest everywhere before; after, two cleared blocks touching at a corner,
    one 10 x 10 block on the pixel without data, and a small 5 x 5 block (below 1 ha)."""
    before = np.full((SIZE, SIZE), 0.95, "float32")
    after = before.copy()
    after[20:30, 20:30] = 0.05
    after[30:40, 30:40] = 0.05  # touches the first block only at a corner: same 8-connected patch
    after[95:105, 95:105] = 0.05
    after[200:205, 200:205] = 0.05
    for season, p in [(BEFORE, before), (AFTER, after)]:
        write_tif(folder / f"{AOI}_{season}_forest_prob.tif", p, np.nan)
    # the record and models.json the CPU prediction stage would write
    (folder / "models.json").write_text(json.dumps({"device": "cpu", "torch_threads": 4}))
    outs = [folder / f"{AOI}_{s}_forest_prob.tif" for s in [BEFORE, AFTER]] + [folder / "models.json"]
    annual.write_record(folder / "predict_cpu.json", {}, {}, outs)


def run_stages(folder):
    for script in [
        "scripts/predict/make_yearly_change.py",
        "scripts/predict/make_patches.py",
        "scripts/data/make_release.py",
    ]:
        load_script(script).main(AOI, BEFORE, AFTER)


def test_change_patches_and_release(work):
    write_probs(work)
    run_stages(work)

    prefix = f"{AOI}_{BEFORE}_{AFTER}"
    with rasterio.open(work / f"{prefix}_change.tif") as src:
        change = src.read(1)
    assert change[100, 100] == 255 and change[25, 25] == 1 and change[202, 202] == 0
    numbers = json.loads((work / "change.json").read_text())
    # 200 px in the corner-touching patch; the masked block keeps 99 px, and the opening takes more: dropped
    assert numbers["change"]["patches"] == 1 and numbers["change"]["px"] == 200

    patches = json.loads((work / f"{prefix}_patches.geojson").read_text())["features"]
    assert [f["id"] for f in patches] == [f"{AOI}-2026-0001"]
    geom = shape(patches[0]["geometry"])
    assert geom.is_valid and geom.geom_type == "MultiPolygon" and len(geom.geoms) == 2
    assert patches[0]["properties"]["area_ha"] == 2.0
    assert abs(geom.centroid.x - 82.70) < 0.1 and abs(geom.centroid.y - 22.97) < 0.1  # lon / lat, not UTM
    chips = sorted(p.name for p in (work / "chips").glob("*.png"))
    assert chips == [f"{AOI}-2026-0001_{BEFORE}.png", f"{AOI}-2026-0001_{AFTER}.png"]

    release = work / "release"
    names = {p.name for p in release.iterdir()}
    assert {"catalog.json", "run_manifest.json", "summary.md", "SHA256SUMS", "chips.zip"} <= names
    assert not any("preview" in n or n.endswith(".html") for n in names)
    for tif in release.glob("*.tif"):
        with rasterio.open(tif) as src:
            assert src.tags(ns="IMAGE_STRUCTURE")["LAYOUT"] == "COG"
    with zipfile.ZipFile(release / "chips.zip") as z:
        assert sorted(z.namelist()) == chips
    manifest = json.loads((release / "run_manifest.json").read_text())
    assert manifest["after"]["season"] == AFTER and manifest["gate"] == "NOT_CHECKED"
    assert manifest["after"]["download"] == "not made in this folder" and manifest["models"]["device"] == "cpu"
    assert f"{AOI}_{AFTER}_composite.tif" in manifest["files"]  # next year's before composite
    sums = (release / "SHA256SUMS").read_text().splitlines()
    assert len(sums) == len(names) - 1
    for line in sums:
        digest, name = line.split("  ")
        assert P.sha256(release / name) == digest


def test_stac_validation_finds_an_error(work):
    write_probs(work)
    run_stages(work)
    mr = load_script("scripts/data/make_release.py")
    item = work / "release" / f"{AOI}_{AFTER}.json"
    data = json.loads(item.read_text())
    data["properties"]["proj:shape"] = "not a shape"
    item.write_text(json.dumps(data))
    with pytest.raises(Exception, match="Validation failed"):
        mr.validate_stac(work / "release" / "catalog.json")


def test_stages_skip_when_nothing_changed(work, capsys):
    write_probs(work)
    yc = load_script("scripts/predict/make_yearly_change.py")
    yc.main(AOI, BEFORE, AFTER)
    yc.main(AOI, BEFORE, AFTER)
    assert "up to date, skipped" in capsys.readouterr().out
    write_probs(work)  # same values, same bytes: still up to date
    p = work / f"{AOI}_{AFTER}_forest_prob.tif"
    with rasterio.open(p) as src:
        a = src.read(1)
    a[0, 0] = 0.5  # one changed input pixel: the stage runs again
    write_tif(p, a, np.nan)
    yc.main(AOI, BEFORE, AFTER)
    assert "up to date" not in capsys.readouterr().out


def test_a_folder_keeps_its_season_pair(work):
    annual.check_pair(work, AOI, BEFORE, AFTER)
    annual.check_pair(work, AOI, BEFORE, AFTER)  # the same pair again is fine
    with pytest.raises(SystemExit, match="was made for"):
        annual.check_pair(work, AOI, "dj2024", AFTER)


def test_prediction_stage(work, monkeypatch, tmp_path):
    import segmentation_models_pytorch as smp
    import torch

    torch.manual_seed(0)
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / P.STATS_FILE).write_text("{}")
    settings = {}
    for seed in range(3):
        path = model_dir / f"unet_all_seed{seed}_v2.pt"
        torch.save(smp.Unet("resnet34", encoder_weights=None, in_channels=6, classes=1).state_dict(), path)
        settings[f"unet_all_seed{seed}_v2"] = {"file": path.name, "path": path, "mean": [0.1] * 6, "std": [0.05] * 6}
    pp = load_script("scripts/predict/predict_pair.py")
    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    monkeypatch.setattr(pp.P, "release_models", lambda names, folder: settings)
    pp.main(AOI, BEFORE, AFTER)
    assert torch.get_num_threads() == 4
    with rasterio.open(work / f"{AOI}_{AFTER}_forest_prob.tif") as src:
        prob = src.read(1)
        assert src.tags(ns="IMAGE_STRUCTURE")["LAYOUT"] == "COG"
    assert np.isnan(prob[100, 100]) and np.isnan(prob).sum() == 1
    assert ((prob[~np.isnan(prob)] >= 0) & (prob[~np.isnan(prob)] <= 1)).all()
    info = json.loads((work / "models.json").read_text())
    assert info["device"] == "cpu" and info["torch_threads"] == 4


def test_before_composite_hash_checks(work, tmp_path):
    gb = load_script("scripts/data/get_before_composite.py")
    inputs = work / "inputs"
    inputs.mkdir()
    (inputs / f"{AOI}_t2_composite.tif").write_bytes(b"not the published file")
    (work / f"{AOI}_{BEFORE}_composite.tif").unlink()
    with pytest.raises(SystemExit, match="sha256 of"):
        gb.main(AOI, BEFORE, AFTER)
    assert not (work / f"{AOI}_{BEFORE}_composite.tif").exists()


def test_before_composite_of_a_yearly_release(tmp_path, monkeypatch, no_network):
    monkeypatch.setenv("WORK_DIR", str(tmp_path))
    gb = load_script("scripts/data/get_before_composite.py")
    folder = annual.work_dir(AOI, "dj2028")
    inputs = folder / "inputs"
    inputs.mkdir()
    comp = inputs / f"{AOI}_dj2027_composite.tif"
    comp.write_bytes(b"composite bytes")
    manifest = {"aoi": AOI, "after": {"season": "dj2027"}, "files": {comp.name: {"sha256": P.sha256(comp)}}}
    (inputs / "audit-2027-r2_run_manifest.json").write_text("{}")  # a local copy is never used
    monkeypatch.setattr(gb, "release_manifest", lambda tag: manifest)
    with pytest.raises(SystemExit, match="not a yearly release"):
        gb.main(AOI, "dj2027", "dj2028", "pilot-2027-123")
    gb.main(AOI, "dj2027", "dj2028", "audit-2027-r2")
    assert P.sha256(folder / f"{AOI}_dj2027_composite.tif") == P.sha256(comp)
    manifest["after"]["season"] = "dj2026"
    (folder / "before.json").unlink()
    with pytest.raises(SystemExit, match="not for"):
        gb.main(AOI, "dj2027", "dj2028", "audit-2027-r2")


def test_chips_are_square():
    mp = load_script("scripts/predict/make_patches.py")
    box = (slice(50, 60), slice(10, 210))  # a long thin patch: 10 rows, 200 columns
    side = mp.chip_side(box)
    rows = mp.chip_window(box[0], side, 1000)
    cols = mp.chip_window(box[1], side, 1000)
    assert side == 220 and rows[1] == cols[1] == 220
    assert rows[0] <= 50 and rows[0] + rows[1] >= 60 and cols[0] <= 10 and cols[0] + cols[1] >= 210
    assert mp.chip_side((slice(0, 3), slice(0, 3))) == 64
    assert mp.chip_window(slice(0, 3), 64, 1000) == (0, 64)  # moved inside the grid at the edge
    assert mp.chip_window(slice(0, 3), 64, 40) == (0, 40)  # cut to a grid smaller than the chip


def test_release_only_takes_recorded_cpu_files(work):
    write_probs(work)
    run_stages(work)
    mr = load_script("scripts/data/make_release.py")
    prob = work / f"{AOI}_{AFTER}_forest_prob.tif"
    good = prob.read_bytes()
    prob.write_bytes(good + b"x")  # changed after its stage ran
    with pytest.raises(SystemExit, match="not the file its stage recorded"):
        mr.main(AOI, BEFORE, AFTER)
    prob.write_bytes(good)
    (work / "predict_cuda.json").write_text("{}")
    with pytest.raises(SystemExit, match="GPU prediction"):
        mr.main(AOI, BEFORE, AFTER)
    (work / "predict_cuda.json").unlink()
    (work / "chips" / "extra.png").write_bytes(b"not made by the stage")
    with pytest.raises(SystemExit, match="chips folder"):
        mr.main(AOI, BEFORE, AFTER)
    (work / "chips" / "extra.png").unlink()
    (work / "patches_stage.json").unlink()
    with pytest.raises(SystemExit, match="patches_stage.json"):
        mr.main(AOI, BEFORE, AFTER)


def test_cpu_and_gpu_predictions_never_share_a_folder(work, monkeypatch):
    pp = load_script("scripts/predict/predict_pair.py")
    monkeypatch.setattr(pp.P, "release_models", lambda names, folder: {})
    monkeypatch.setattr(pp.P, "model_dir", lambda: work)
    (work / pp.P.STATS_FILE).write_text("{}")
    (work / "predict_cpu.json").write_text("{}")
    with pytest.raises(SystemExit, match="cpu prediction"):
        pp.main(AOI, BEFORE, AFTER, "cuda")


def test_overviews_must_use_the_right_resampling(tmp_path):
    mr = load_script("scripts/data/make_release.py")
    like = tmp_path / "like.tif"
    write_tif(like, np.zeros((1, 2048, 2048), "uint8"), 255)
    data = np.zeros((2048, 2048), "uint8")
    annual.write_cog(tmp_path / "a_change.tif", data, like, 255, "NEAREST")
    annual.write_cog(tmp_path / "a_forest_prob.tif", data.astype("float32"), like, np.nan, "AVERAGE")
    mr.check_cogs(tmp_path)
    with rasterio.open(tmp_path / "a_change.tif") as src:
        assert src.overviews(1)  # big enough to have overviews, so the tag is really checked
    annual.write_cog(tmp_path / "b_valid_count.tif", data, like, 255, "AVERAGE")
    with pytest.raises(SystemExit, match="NEAREST"):
        mr.check_cogs(tmp_path)
