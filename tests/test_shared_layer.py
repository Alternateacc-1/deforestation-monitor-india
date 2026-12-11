"""The shared U-Net + LightGBM layer of the Hasdeo runs from Dec 2026-Jan 2027, on synthetic data.

A small LightGBM model, a test stats file, test parity fixtures and a test hash list stand in for the released
files, so no download is needed.
"""

import json

import numpy as np
import pytest
import rasterio
from test_annual import AOI, SIZE, TEST_AOI, load_script, use_test_train_stats, write_tif
from test_predict import fake_metrics

from defmon import annual, bytecount, s2_items
from defmon import predict as P

BEFORE, AFTER = "dj2026", "dj2027"
PREFIX = f"{AOI}_{BEFORE}_{AFTER}"
DATES = ["2026-12-03", "2026-12-08", "2026-12-18", "2027-01-02", "2027-01-12"]
# rough reflectance of forest and bare ground, in the order of FILE_BANDS (as scripts/data/make_dry_inputs.py)
FOREST = [0.03, 0.05, 0.03, 0.30, 0.15, 0.07]
BARE = [0.10, 0.14, 0.18, 0.24, 0.32, 0.26]
BOTH = [(slice(20, 30), slice(20, 30)), (slice(30, 40), slice(30, 40))]  # 200 px, touching at a corner
UNET_ONLY = (slice(150, 165), slice(150, 165))  # change only in the U-Net scores
LGBM_ONLY = (slice(60, 75), slice(60, 75))  # bare in the after composite, but the U-Net scores stay forest
# two 1 ha patches, one in each map, that overlap in 7 x 7 = 49 px: the overlap stays (no new size filter)
UNET_PART = (slice(200, 215), slice(20, 35))
LGBM_PART = (slice(208, 223), slice(28, 43))
OVERLAP = (slice(208, 215), slice(28, 35))


def bands_of(values, rng):
    noise = rng.uniform(-0.005, 0.005, (6, SIZE, SIZE))
    return (np.array(values)[:, None, None] + noise).astype("float32")


def lgbm_model(path):
    """A small LightGBM model that tells forest from bare ground on the 9 features of predict.lgbm_prob."""
    import lightgbm as lgb

    rng = np.random.default_rng(0)
    x = np.concatenate([bands_of(FOREST, rng)[:, :20, :20], bands_of(BARE, rng)[:, :20, :20]], axis=2)
    feats = np.concatenate([x, P.index_bands(x)]).reshape(9, -1).T
    labels = np.concatenate([np.ones((20, 20)), np.zeros((20, 20))], axis=1).ravel()
    params = {"objective": "binary", "num_leaves": 4, "verbose": -1, "seed": 0}
    lgb.train(params, lgb.Dataset(feats, labels), 30).save_model(str(path))


def write_hashes(models, hash_file):
    hash_file.write_text("".join(f"{P.sha256(p)}  {p.name}\n" for p in sorted(models.iterdir())))


def write_fixtures(models, shift=0.0):
    """Test parity fixtures: two windows and this model's own output on them (+ shift)."""
    rng = np.random.default_rng(1)
    inputs = np.stack([bands_of(FOREST, rng)[:, :16, :16], bands_of(BARE, rng)[:, :16, :16]])
    out = np.stack([P.lgbm_prob(x, models / "lgbm_all_v2.txt") for x in inputs]) + np.float32(shift)
    np.savez(models / "parity_fixtures_v2.npz", inputs=inputs, lgbm_all_v2_cpu=out.astype("float32"))


@pytest.fixture
def shared_work(tmp_path, monkeypatch, no_network):
    """A work folder of a Dec 2025-Jan 2026 -> Dec 2026-Jan 2027 run on the 256 px test grid, after the prediction
    stage, with test model files in MODEL_DIR."""
    monkeypatch.setenv("WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setattr(annual, "load_aoi", lambda name: TEST_AOI)
    folder = annual.work_dir(AOI, AFTER)
    annual.check_pair(folder, AOI, BEFORE, AFTER)
    items = [{"id": f"item{i}", "datetime": f"{d}T05:20:00Z", "cloud_cover": 10.0} for i, d in enumerate(DATES)]
    est = {"aoi": AOI, "season": AFTER, "aoi_settings": s2_items.download_settings(TEST_AOI), "max_cloud_pct": 40}
    est.update(cap_mb=bytecount.CAP_MB, items=items, total_mb=100.0, over_cap=False)
    (folder / "estimate.json").write_text(json.dumps(est))
    rng = np.random.default_rng(3)
    before = bands_of(FOREST, rng)
    after = bands_of(FOREST, rng)
    for block in [*BOTH, LGBM_ONLY, LGBM_PART]:
        after[(slice(None), *block)] = bands_of(BARE, rng)[(slice(None), *block)]
    after[:, 100, 100] = np.nan
    write_tif(folder / f"{AOI}_{BEFORE}_composite.tif", before, np.nan)
    write_tif(folder / f"{AOI}_{AFTER}_composite.tif", after, np.nan)
    write_tif(folder / f"{AOI}_{AFTER}_valid_count.tif", np.full((SIZE, SIZE), 6, "uint8"), None)
    (folder / "download.json").write_text(json.dumps({"bytes": 1}))
    choice = {"season": BEFORE, "tag": "audit-2026-hasdeo", "file": f"{AOI}_{BEFORE}_composite.tif"}
    choice.update(sha256="0" * 64, skipped=[])
    (folder / "before_choice.json").write_text(json.dumps(choice))
    annual.write_record(folder / "before.json", {}, choice, [folder / f"{AOI}_{BEFORE}_composite.tif"])
    fetched = [folder / f"{AOI}_{AFTER}_{k}.tif" for k in ["composite", "valid_count"]] + [folder / "download.json"]
    annual.write_record(folder / "fetch.json", {"estimate.json": folder / "estimate.json"}, {}, fetched)

    # U-Net scores: forest before; after, change in the "both" blocks and the U-Net-only block
    p_before = np.full((SIZE, SIZE), 0.95, "float32")
    p_after = p_before.copy()
    for block in [*BOTH, UNET_ONLY, UNET_PART]:
        p_after[block] = 0.05
    p_after[100, 100] = np.nan
    for season, p in [(BEFORE, p_before), (AFTER, p_after)]:
        write_tif(folder / f"{AOI}_{season}_forest_prob.tif", p, np.nan)
    (folder / "models.json").write_text(json.dumps({"release": "models-v2", "device": "cpu", "torch_threads": 4}))
    outs = [folder / f"{AOI}_{s}_forest_prob.tif" for s in [BEFORE, AFTER]] + [folder / "models.json"]
    comps = {f"{AOI}_{s}_composite.tif": folder / f"{AOI}_{s}_composite.tif" for s in [BEFORE, AFTER]}
    annual.write_record(folder / "predict_cpu.json", comps, {}, outs)

    use_test_train_stats(tmp_path, monkeypatch)  # MODEL_DIR = tmp_path / "train", hash list tmp_path / "hashes"
    models = tmp_path / "train"
    fake_metrics(tmp_path / "metrics")
    stats = load_script("scripts/train/make_model_stats.py").build(tmp_path / "metrics")
    (models / P.STATS_FILE).write_text(json.dumps(stats))
    lgbm_model(models / "lgbm_all_v2.txt")
    write_fixtures(models)
    write_hashes(models, tmp_path / "hashes")
    return folder


def run_stages(folder):
    for script in [
        "scripts/data/quality_gate.py",
        "scripts/predict/make_yearly_change.py",
        "scripts/predict/make_shared_change.py",
        "scripts/predict/make_patches.py",
        "scripts/data/drift_report.py",
        "scripts/data/make_release.py",
    ]:
        load_script(script).main(AOI, BEFORE, AFTER)


def read(path):
    with rasterio.open(path) as src:
        return src.read(1), src.tags(ns="IMAGE_STRUCTURE")


def test_the_shared_layer_is_where_both_maps_show_change(shared_work, capsys):
    for script in ["scripts/data/quality_gate.py", "scripts/predict/make_yearly_change.py"]:
        load_script(script).main(AOI, BEFORE, AFTER)
    capsys.readouterr()
    load_script("scripts/predict/make_shared_change.py").main(AOI, BEFORE, AFTER)
    printed = capsys.readouterr().out.splitlines()
    run_stages(shared_work)  # the shared stage is up to date now
    shared_path = shared_work / f"{PREFIX}_shared_change.tif"
    lgbm_path = shared_work / f"{PREFIX}_lgbm_change.tif"
    unet, _ = read(shared_work / f"{PREFIX}_change.tif")
    lgbm, _ = read(lgbm_path)
    shared, tags = read(shared_path)
    assert tags["LAYOUT"] == "COG"
    assert bool(np.array_equal(shared == 255, unet == 255)) and shared[100, 100] == 255
    assert bool(np.array_equal(shared == 1, (unet == 1) & (lgbm == 1)))
    for block in BOTH:
        assert (shared[block] == 1).all()
    assert (shared[UNET_ONLY] == 0).all() and (unet[UNET_ONLY] == 1).all()
    assert (shared[LGBM_ONLY] == 0).all() and (lgbm[LGBM_ONLY] == 1).all()
    assert (shared[OVERLAP] == 1).all() and shared[UNET_PART].sum() == 49 and shared[LGBM_PART].sum() == 49
    assert json.loads((shared_work / "shared.json").read_text())["px"] == 249
    # file names and sha256 only, never the numbers
    assert printed[:2] == [f"saved {p.name} sha256 {P.sha256(p)}" for p in [shared_path, lgbm_path]]
    assert printed[2:] == ["saved shared.json (numbers not printed)"]

    release = shared_work / "release"
    names = {p.name for p in release.iterdir()}
    assert f"{PREFIX}_shared_change.tif" in names and f"{PREFIX}_lgbm_change.tif" not in names
    change_item = json.loads((release / f"{PREFIX}_change.json").read_text())
    asset = change_item["assets"]["shared_change"]
    assert asset["href"] == f"./{PREFIX}_shared_change.tif"
    assert asset["title"] == (
        "canopy change where the U-Net and LightGBM 1 ha change maps both show change (1 both, 0 not both, 255 no data)"
    )
    manifest = json.loads((release / "run_manifest.json").read_text())
    layer = manifest["shared_layer"]
    assert layer["px"] == 249 and layer["ha"] == 2.49 and layer["lgbm_parity"] == "pass"
    assert layer["parity_max_abs"] == 1e-6 and manifest["versions"]["lightgbm"] != "not installed"
    lgbm_map = layer["lgbm_change_map_not_released"]
    assert lgbm_map == {f"{PREFIX}_lgbm_change.tif": P.sha256(shared_work / f"{PREFIX}_lgbm_change.tif")}
    assert layer["lgbm_model"] == {"lgbm_all_v2.txt": P.sha256(P.model_dir() / "lgbm_all_v2.txt")}

    mr = load_script("scripts/data/make_release.py")
    said = mr.SHARED_LABEL + mr.shared_line()
    summary = (release / "summary.md").read_text(encoding="utf-8")
    rows = [line for line in summary.splitlines() if line.startswith("| ")]
    one_ha = next(i for i, row in enumerate(rows) if row.startswith("| Mapped change, patches of at least 1 ha |"))
    assert rows[one_ha + 1] == "| Change shown by both models (U-Net and LightGBM 1 ha maps) | 2.49 ha |"
    accuracy = summary.split("## Accuracy\n\n")[1].split("\n\n")
    assert accuracy[0].startswith("Change layer: ") and accuracy[1] == said
    assert accuracy[2].startswith("Forest layer: ")
    notes = (shared_work / "notes.md").read_text(encoding="utf-8").split("\n\n")
    first, change, forest = mr.statements(AOI, BEFORE, AFTER, [], "models-v2")
    assert notes == [mr.FRAMING, *change, said, forest + "\n"]


def test_the_release_needs_the_shared_record(shared_work):
    run_stages(shared_work)
    (shared_work / "shared_stage.json").unlink()
    with pytest.raises(SystemExit, match="shared_stage.json"):
        load_script("scripts/data/make_release.py").main(AOI, BEFORE, AFTER)


@pytest.mark.parametrize("shift", [2e-6, np.nan])
def test_lightgbm_must_match_the_parity_fixtures(shared_work, tmp_path, shift):
    write_fixtures(tmp_path / "train", shift)
    write_hashes(tmp_path / "train", tmp_path / "hashes")
    load_script("scripts/predict/make_yearly_change.py").main(AOI, BEFORE, AFTER)
    with pytest.raises(SystemExit, match="parity fixtures"):
        load_script("scripts/predict/make_shared_change.py").main(AOI, BEFORE, AFTER)
    assert not (shared_work / "shared_stage.json").exists()


def test_lightgbm_parity_is_checked_also_when_up_to_date(shared_work, monkeypatch):
    load_script("scripts/predict/make_yearly_change.py").main(AOI, BEFORE, AFTER)
    load_script("scripts/predict/make_shared_change.py").main(AOI, BEFORE, AFTER)
    # same files, but LightGBM now gives other values (as another build could): the record alone would skip the stage
    real = P.lgbm_prob
    monkeypatch.setattr(P, "lgbm_prob", lambda bands, path: real(bands, path) + np.float32(2e-6))
    with pytest.raises(SystemExit, match="parity fixtures"):
        load_script("scripts/predict/make_shared_change.py").main(AOI, BEFORE, AFTER)


def test_the_no_data_areas_must_agree(shared_work):
    load_script("scripts/predict/make_yearly_change.py").main(AOI, BEFORE, AFTER)
    path = shared_work / f"{PREFIX}_change.tif"
    unet, _ = read(path)
    unet[0, 0] = 255  # a valid pixel marked as no data
    write_tif(path, unet, 255)
    with pytest.raises(SystemExit, match="no-data area"):
        load_script("scripts/predict/make_shared_change.py").main(AOI, BEFORE, AFTER)


def test_only_models_v2_get_the_layer(shared_work):
    (shared_work / "models.json").write_text(json.dumps({"release": "models-v3", "device": "cpu", "torch_threads": 4}))
    with pytest.raises(SystemExit, match="models-v2 only"):
        load_script("scripts/predict/make_shared_change.py").main(AOI, BEFORE, AFTER)


def test_which_runs_get_the_layer():
    assert annual.shared_layer("hasdeo_large", "dj2027") and annual.shared_layer("hasdeo_large", "dj2030")
    assert not annual.shared_layer("hasdeo_large", "dj2026")  # also a re-run of Dec 2025-Jan 2026
    assert not annual.shared_layer("singrauli", "dj2027")
