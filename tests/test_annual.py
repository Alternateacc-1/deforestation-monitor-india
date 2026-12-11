"""Stages of the yearly run on synthetic data: prediction, gate, change, patches, drift, release folder."""

import importlib.util
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import rasterio
from affine import Affine
from shapely.geometry import shape

from defmon import annual, bytecount, s2_items
from defmon import predict as P

REPO = Path(__file__).resolve().parents[1]
AOI, BEFORE, AFTER = "hasdeo_large", "dj2025", "dj2026"
TRANSFORM = Affine(10, 0, 672070, 0, -10, 2540810)
SIZE = 256
GRID = {"crs": "EPSG:32644", "left": 672070, "top": 2540810, "width": SIZE, "height": SIZE, "res": 10}
TEST_AOI = {"s2_tile": "MGRS-44QPL", "grid": GRID, "bbox": [82.675, 22.709, 82.954, 22.967]}
DATES = ["2025-12-03", "2025-12-08", "2025-12-18", "2026-01-02", "2026-01-12"]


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


def write_estimate(folder, dates=DATES):
    items = [{"id": f"item{i}", "datetime": f"{d}T05:20:00Z", "cloud_cover": 10.0} for i, d in enumerate(dates)]
    est = {"aoi": AOI, "season": AFTER, "aoi_settings": s2_items.download_settings(TEST_AOI), "max_cloud_pct": 40}
    est.update(cap_mb=bytecount.CAP_MB, items=items, total_mb=100.0, over_cap=False)
    (folder / "estimate.json").write_text(json.dumps(est))


@pytest.fixture
def work(tmp_path, monkeypatch, no_network):
    """A work folder as stages 0-1 leave it, on a 256 px test grid: estimate, before choice, two synthetic
    composites (the after one has no valid data at (100, 100)) and the count layer, with their records. The drift
    baseline is a test train_stats file in MODEL_DIR, listed in a test hash file."""
    monkeypatch.setenv("WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setattr(annual, "load_aoi", lambda name: TEST_AOI)
    folder = annual.work_dir(AOI, AFTER)
    annual.check_pair(folder, AOI, BEFORE, AFTER)
    write_estimate(folder)
    rng = np.random.default_rng(3)
    for season in [BEFORE, AFTER]:
        bands = rng.uniform(0.02, 0.3, (6, SIZE, SIZE)).astype("float32")
        if season == AFTER:
            bands[:, 100, 100] = np.nan
        write_tif(folder / f"{AOI}_{season}_composite.tif", bands, np.nan)
    write_tif(folder / f"{AOI}_{AFTER}_valid_count.tif", np.full((SIZE, SIZE), 6, "uint8"), None)
    (folder / "download.json").write_text(json.dumps({"bytes": 1}))
    choice = {"season": BEFORE, "tag": "composites-v1", "file": f"{AOI}_t2_composite.tif", "sha256": "0" * 64}
    choice["skipped"] = []
    (folder / "before_choice.json").write_text(json.dumps(choice))
    annual.write_record(folder / "before.json", {}, choice, [folder / f"{AOI}_{BEFORE}_composite.tif"])
    fetched = [folder / f"{AOI}_{AFTER}_{k}.tif" for k in ["composite", "valid_count"]] + [folder / "download.json"]
    annual.write_record(folder / "fetch.json", {"estimate.json": folder / "estimate.json"}, {}, fetched)
    use_test_train_stats(tmp_path, monkeypatch)
    return folder


def use_test_train_stats(tmp_path, monkeypatch):
    """A test train_stats file in MODEL_DIR (the drift baseline), listed in a test hash file."""
    models = tmp_path / "train"
    models.mkdir()
    edges = {"q01": 0.0, "q99": 1.0, "mean": 0.1, "std": 0.05, "psi_outer_edges": "-inf / +inf"}
    edges["psi_inner_edges"] = [0.02 + 0.03 * i for i in range(1, 10)]
    stats = {"release": "models-v2", "bands": {b: edges for b in P.FILE_BANDS}}
    (models / "train_stats_v2.json").write_text(json.dumps(stats))
    (tmp_path / "hashes").write_text(f"{P.sha256(models / 'train_stats_v2.json')}  train_stats_v2.json\n")
    monkeypatch.setenv("MODEL_DIR", str(models))
    monkeypatch.setattr(P, "HASH_FILE", tmp_path / "hashes")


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
    (folder / "models.json").write_text(json.dumps({"release": "models-v2", "device": "cpu", "torch_threads": 4}))
    outs = [folder / f"{AOI}_{s}_forest_prob.tif" for s in [BEFORE, AFTER]] + [folder / "models.json"]
    comps = {f"{AOI}_{s}_composite.tif": folder / f"{AOI}_{s}_composite.tif" for s in [BEFORE, AFTER]}
    annual.write_record(folder / "predict_cpu.json", comps, {}, outs)


def run_stages(folder):
    for script in [
        "scripts/data/quality_gate.py",
        "scripts/predict/make_yearly_change.py",
        "scripts/predict/make_patches.py",
        "scripts/data/drift_report.py",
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
    assert {"gate.json", "drift.json", "drift.md", f"{AOI}_{AFTER}_valid_count.tif"} <= names
    assert not any("preview" in n or n.endswith(".html") for n in names)
    for tif in release.glob("*.tif"):
        with rasterio.open(tif) as src:
            assert src.tags(ns="IMAGE_STRUCTURE")["LAYOUT"] == "COG"
    with zipfile.ZipFile(release / "chips.zip") as z:
        assert sorted(z.namelist()) == chips
    manifest = json.loads((release / "run_manifest.json").read_text())
    assert manifest["after"]["season"] == AFTER and manifest["gate"] == "PASS" and manifest["gate_failed"] == []
    assert manifest["after"]["download"] == {"bytes": 1} and manifest["models"]["device"] == "cpu"
    assert manifest["before"]["source"]["tag"] == "composites-v1" and manifest["interval_years"] == 1
    summary = (release / "summary.md").read_text(encoding="utf-8")
    assert "Data-quality gate | PASS" in summary and "## Accuracy" in summary
    assert "and a 1-year interval. Their accuracy has not been measured." in summary
    assert "after (Dec 2025-Jan 2026) was not." in summary and "No change patch" not in summary
    assert manifest["dry_run"] is False and manifest["release_tag"] == "none"
    notes = (work / "notes.md").read_text(encoding="utf-8")  # the release notes: statements, no run numbers
    assert notes.startswith("Detected canopy change with stated uncertainty.") and "notes.md" not in names
    assert "2.0 ha" not in notes and "patches" not in notes and "Dry run" not in notes
    assert f"{AOI}_{AFTER}_composite.tif" in manifest["files"]  # next year's before composite
    sums = (release / "SHA256SUMS").read_text().splitlines()
    assert len(sums) == len(names) - 1
    for line in sums:
        digest, name = line.split("  ")
        assert P.sha256(release / name) == digest


def test_a_pair_without_patches_says_so(work):
    write_probs(work)
    for season in [BEFORE, AFTER]:  # forest in both seasons: no change at all
        write_tif(work / f"{AOI}_{season}_forest_prob.tif", np.full((SIZE, SIZE), 0.95, "float32"), np.nan)
    outs = [work / f"{AOI}_{s}_forest_prob.tif" for s in [BEFORE, AFTER]] + [work / "models.json"]
    comps = {f"{AOI}_{s}_composite.tif": work / f"{AOI}_{s}_composite.tif" for s in [BEFORE, AFTER]}
    annual.write_record(work / "predict_cpu.json", comps, {}, outs)
    run_stages(work)
    summary = (work / "release" / "summary.md").read_text(encoding="utf-8")
    assert "No change patch of at least 1 ha was mapped for this pair." in summary
    assert "No change patch" not in (work / "notes.md").read_text(encoding="utf-8")
    # the file names do not show that nothing was mapped
    prefix = f"{AOI}_{BEFORE}_{AFTER}"
    assert (work / "release" / f"{prefix}_patches.geojson").is_file()
    assert (work / "release" / "chips.zip").is_file()


# the shared U-Net + LightGBM layer is made from Dec 2026-Jan 2027 only (tests/test_shared_layer.py)
def test_a_run_without_the_layer_writes_nothing(work, capsys):
    write_probs(work)
    stage = load_script("scripts/predict/make_shared_change.py")
    stage.main(AOI, BEFORE, AFTER)
    assert "shared layer: not made" in capsys.readouterr().out
    assert not list(work.glob("*shared*")) and not list(work.glob("*lgbm*"))


def test_a_run_without_the_layer_refuses_one(work):
    write_probs(work)
    (work / "shared_stage.json").write_text("{}")
    with pytest.raises(SystemExit, match="does not get"):
        run_stages(work)


def grid_of(path):
    with rasterio.open(path) as src:
        return src.crs, src.transform, src.width, src.height


def test_every_raster_is_on_the_composite_grid(work):
    write_probs(work)
    run_stages(work)
    composite = work / f"{AOI}_{AFTER}_composite.tif"
    load_script("scripts/data/quality_gate.py").check_grid(composite, GRID)  # the aois grid, gate tolerance
    prefix = f"{AOI}_{BEFORE}_{AFTER}"
    released = [f"{AOI}_{AFTER}_composite.tif", f"{AOI}_{AFTER}_valid_count.tif"]
    released += [f"{AOI}_{s}_forest_prob.tif" for s in [BEFORE, AFTER]]
    released += [f"{prefix}_change.tif", f"{prefix}_change_05ha.tif"]
    assert sorted(p.name for p in (work / "release").glob("*.tif")) == sorted(released)
    assert sorted(p.name for p in work.glob("*.tif")) == sorted(released + [f"{AOI}_{BEFORE}_composite.tif"])
    rasters = sorted(work.glob("*.tif")) + sorted((work / "release").glob("*.tif"))
    for path in rasters:
        assert grid_of(path) == grid_of(composite), path.name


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
    for season in [BEFORE, AFTER]:  # each map on the grid of its composite
        assert grid_of(work / f"{AOI}_{season}_forest_prob.tif") == grid_of(work / f"{AOI}_{season}_composite.tif")
    assert ((prob[~np.isnan(prob)] >= 0) & (prob[~np.isnan(prob)] <= 1)).all()
    info = json.loads((work / "models.json").read_text())
    assert info["device"] == "cpu" and info["torch_threads"] == 4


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


INSUFFICIENT_FILES = {"gate.json", "drift.json", "drift.md", "run_manifest.json", "summary.md", "SHA256SUMS"}


def release_after_gate(folder, items_only=False):
    load_script("scripts/data/quality_gate.py").main(AOI, BEFORE, AFTER, items_only)
    for script in ["scripts/data/drift_report.py", "scripts/data/make_release.py"]:
        load_script(script).main(AOI, BEFORE, AFTER)
    return folder / "release"


def test_insufficient_items_release_has_no_maps(work):
    write_estimate(work, DATES[:4])
    for name in ["before.json", "fetch.json"]:  # nothing would have been downloaded
        (work / name).unlink()
    release = release_after_gate(work, items_only=True)
    assert {p.name for p in release.iterdir()} == INSUFFICIENT_FILES
    manifest = json.loads((release / "run_manifest.json").read_text())
    assert manifest["gate"] == "INSUFFICIENT_DATA" and manifest["gate_failed"] == ["items"]
    assert "change" not in manifest and "models" not in manifest
    assert set(manifest["files"]) == {"gate.json", "drift.json", "drift.md", "summary.md"}
    summary = (release / "summary.md").read_text(encoding="utf-8")
    assert "No maps are published" in summary and "INSUFFICIENT_DATA (failed: items)" in summary
    notes = (work / "notes.md").read_text(encoding="utf-8")
    assert notes.startswith("Detected canopy change") and "No maps are published for this season" in notes
    for line in (release / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        assert P.sha256(release / name) == digest


def test_insufficient_pixels_release_has_no_composite(work):
    bands = np.full((6, SIZE, SIZE), 0.05, "float32")
    bands[0, :10] = np.nan  # 10 rows without data: below 99% valid
    write_tif(work / f"{AOI}_{AFTER}_composite.tif", bands, np.nan)
    fetched = [work / f"{AOI}_{AFTER}_{k}.tif" for k in ["composite", "valid_count"]] + [work / "download.json"]
    annual.write_record(work / "fetch.json", {"estimate.json": work / "estimate.json"}, {}, fetched)
    write_probs(work)  # maps in the folder are never released for such a year
    release = release_after_gate(work)
    assert {p.name for p in release.iterdir()} == INSUFFICIENT_FILES
    assert json.loads((release / "drift.json").read_text())["input"]["bands"]["blue"]["n"] == SIZE * (SIZE - 10)
    (work / "fetch.json").unlink()  # a downloaded composite needs its record
    with pytest.raises(SystemExit, match="fetch.json"):
        load_script("scripts/data/make_release.py").main(AOI, BEFORE, AFTER)


@pytest.mark.parametrize("status", ["ITEMS_OK", "ERROR", "NOT_CHECKED", None])
def test_release_needs_a_final_gate_result(work, status):
    write_probs(work)
    run_stages(work)
    gate = work / "gate.json"
    if status is None:
        gate.unlink()
    else:
        gate.write_text(json.dumps({**json.loads(gate.read_text()), "status": status}))
    with pytest.raises(SystemExit, match="gate status|no gate.json"):
        load_script("scripts/data/make_release.py").main(AOI, BEFORE, AFTER)


@pytest.mark.parametrize("record", ["gate_stage.json", "drift_stage.json"])
@pytest.mark.parametrize("passed", [True, False])
def test_release_needs_the_gate_and_drift_records(work, record, passed):
    if passed:
        write_probs(work)
        run_stages(work)
    else:
        write_estimate(work, DATES[:4])
        release_after_gate(work, items_only=True)
    (work / record).unlink()
    with pytest.raises(SystemExit, match=f"no record of {record}"):
        load_script("scripts/data/make_release.py").main(AOI, BEFORE, AFTER)


def test_release_refuses_a_changed_input(work):
    write_probs(work)
    run_stages(work)
    mr = load_script("scripts/data/make_release.py")
    est = json.loads((work / "estimate.json").read_text())
    est["total_mb"] = 99.0  # the estimate the fetch and the gate read has changed since
    (work / "estimate.json").write_text(json.dumps(est))
    with pytest.raises(SystemExit, match="estimate.json, read by the stage of fetch.json, has changed"):
        mr.main(AOI, BEFORE, AFTER)


def test_release_refuses_a_gate_of_another_pair(work):
    write_probs(work)
    run_stages(work)
    gate = json.loads((work / "gate.json").read_text())
    (work / "gate.json").write_text(json.dumps({**gate, "before": "dj2024"}))
    with pytest.raises(SystemExit, match="another season pair"):
        load_script("scripts/data/make_release.py").main(AOI, BEFORE, AFTER)


def test_aoi_settings_come_from_the_config_next_to_the_code(tmp_path, monkeypatch):
    # a data folder under DEFMON_ROOT may hold an older aois.yaml without slugs; it must not be read
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "aois.yaml").write_text("aois: {hasdeo_large: {grid: {width: 1}}}\n")
    monkeypatch.setattr(annual, "ROOT", tmp_path)
    assert annual.AOIS_CONFIG == REPO / "configs" / "aois.yaml"
    assert annual.load_aoi("hasdeo_large")["grid"]["width"] == 2816


@pytest.fixture
def dry(tmp_path, monkeypatch, no_network):
    """An empty work folder for a dry run on the 256 px test grid."""
    monkeypatch.setenv("WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setattr(annual, "load_aoi", lambda name: TEST_AOI)
    use_test_train_stats(tmp_path, monkeypatch)
    return annual.work_dir(AOI, AFTER)


def test_dry_run_goes_through_the_real_gate(dry):
    make_dry = load_script("scripts/data/make_dry_inputs.py")
    gate = load_script("scripts/data/quality_gate.py")
    make_dry.main(AOI, AFTER)
    with pytest.raises(SystemExit, match="item check"):  # the after composite only after the item check
        make_dry.main(AOI, AFTER, after_composite=True)
    gate.main(AOI, BEFORE, AFTER, items_only=True)
    assert json.loads((dry / "gate.json").read_text())["status"] == "ITEMS_OK"
    load_script("scripts/data/get_before_composite.py").main(AOI, AFTER)  # from inputs/, network blocked
    make_dry.main(AOI, AFTER, after_composite=True)
    gate.main(AOI, BEFORE, AFTER)
    assert json.loads((dry / "gate.json").read_text())["status"] == "PASS"
    write_probs(dry)  # stand-in for the prediction stage
    run_stages(dry)

    release = dry / "release"
    manifest = json.loads((release / "run_manifest.json").read_text())
    assert manifest["dry_run"] is True and manifest["gate"] == "PASS"
    assert manifest["before"]["source"]["tag"] == "synthetic"
    assert "dry_run.json" in json.loads((dry / "fetch.json").read_text())["outputs"]
    first = "Dry run on synthetic inputs: not a result.\n"
    assert (release / "summary.md").read_text(encoding="utf-8").startswith(first)
    assert (dry / "notes.md").read_text(encoding="utf-8").startswith(first)


def test_dry_inputs_never_go_into_a_real_folder(dry):
    write_estimate(dry)  # a real estimate
    with pytest.raises(SystemExit, match="real estimate.json"):
        load_script("scripts/data/make_dry_inputs.py").main(AOI, AFTER)
    assert not (dry / "dry_run.json").exists()


def test_dry_after_composite_needs_the_dry_folder(dry):
    with pytest.raises(SystemExit, match="not a dry-run folder"):
        load_script("scripts/data/make_dry_inputs.py").main(AOI, AFTER, after_composite=True)


def test_dry_count_layer_has_nearest_overviews(tmp_path):
    # the release checks overview resampling only where overviews exist, so the grid must be big enough for them
    make_dry = load_script("scripts/data/make_dry_inputs.py")
    grid = {**GRID, "width": 1024, "height": 1024}
    path = tmp_path / f"{AOI}_{AFTER}_valid_count.tif"
    make_dry.write(path, np.full((1, 1024, 1024), 6, "uint8"), grid, None, overview_resampling="NEAREST")
    with rasterio.open(path) as src:
        assert src.overviews(1)
    load_script("scripts/data/make_release.py").check_cogs(tmp_path)  # stops unless NEAREST
