"""Drift report of a yearly run: how the new season's composite and the forest scores compare with the training data.

Usage: python scripts/data/drift_report.py <aoi> <before> <after>
Needs the final gate result (gate.json PASS or INSUFFICIENT_DATA). Baseline: train_stats_v2.json in MODEL_DIR,
checked against models/models-v2.sha256. For the new composite (pixels valid in all 6 bands), per band: the mean
shift in training standard deviations, the share outside the training 1-99% range and the population stability
index (PSI) over the 10 training decile bins. For a PASS run also, per season, the forest share (score > 0.5) and
the share of scores between 0.25 and 0.75 of the CPU forest maps. A run without a downloaded composite says so.
Descriptive only: no cut-offs, nothing here changes the run. Writes drift.json and drift.md; prints file names only.
"""

import json
import sys

import numpy as np
import rasterio

from defmon import annual
from defmon import predict as P
from defmon.change import valid_pixels

TRAIN_STATS = "train_stats_v2.json"
EXPECTED = 0.1  # share of training pixels per decile bin (the per-bin shares were not stored, only the edges)
FLOOR = 0.0001  # an empty bin counts as 0.01%, so its log stays finite
NO_PIXEL = "not computed: no valid pixel"


def load_train_stats(folder):
    """train_stats_v2.json from `folder`, after its hash check; stops if it does not describe the 6 bands."""
    P.verify_files(folder, [TRAIN_STATS], P.HASH_FILE)
    stats = json.loads((folder / TRAIN_STATS).read_text())
    if stats.get("release") != "models-v2" or list(stats.get("bands", {})) != P.FILE_BANDS:
        raise ValueError(f"{TRAIN_STATS} is not the models-v2 statistics of the bands {P.FILE_BANDS}")
    for name, s in stats["bands"].items():
        missing = {"mean", "std", "q01", "q99", "psi_inner_edges", "psi_outer_edges"} - set(s)
        if missing:
            raise ValueError(f"{TRAIN_STATS}: {name} has no {sorted(missing)}")
        if len(s["psi_inner_edges"]) != 9 or s["psi_outer_edges"] != "-inf / +inf":
            raise ValueError(f"{TRAIN_STATS}: {name} does not have 9 inner PSI edges")
    return stats


def band_drift(values, s):
    """Drift of one band; `values` are the valid pixels (float64), `s` its training statistics."""
    n = values.size
    if n == 0:
        return NO_PIXEL
    mean = float(values.mean())
    # bin = number of inner edges <= value, so a value on an edge goes to the upper bin; outer edges are -inf / +inf
    counts = np.bincount(np.searchsorted(np.array(s["psi_inner_edges"]), values, side="right"), minlength=10)
    shares = np.where(counts == 0, FLOOR, counts / n)
    return {
        "n": int(n),
        "mean": mean,
        "mean_shift_std": (mean - s["mean"]) / s["std"],
        "outside_1_99": float(((values < s["q01"]) | (values > s["q99"])).mean()),
        "psi": float(np.sum((shares - EXPECTED) * np.log(shares / EXPECTED))),
        "bin_counts": counts.tolist(),
    }


def score_drift(prob):
    """Forest share (score > 0.5) and uncertain share (0.25 < score < 0.75) over the pixels with a score."""
    p = prob[~np.isnan(prob)]
    if p.size == 0:
        return NO_PIXEL
    return {
        "n": int(p.size),
        "forest_share": float((p > 0.5).mean()),
        "uncertain_share": float(((p > 0.25) & (p < 0.75)).mean()),
    }


def pct(v):
    return f"{100 * v:.2f}%"


def markdown(report):
    lines = [
        f"# Drift report {report['aoi']}, {report['after']} (before season {report['before']})",
        "",
        f"Data-quality gate: {report['gate']}. Descriptive only: no number here has a cut-off, and none changes the"
        " run or the maps.",
        "",
        "Baseline: train_stats_v2.json (models-v2), the Hasdeo training composites of Dec 2022 - Jan 2023 and"
        " Dec 2024 - Jan 2025. For another region the numbers also show the difference between the regions, not only"
        " change over time.",
        "",
        f"## New season's composite ({report['after']}), pixels valid in all 6 bands",
        "",
    ]
    if isinstance(report["input"], str):
        lines.append(report["input"].capitalize() + ".")
    else:
        lines += ["| band | mean shift (training std) | outside training 1-99% | PSI (10 bins) |", "|---|---|---|---|"]
        for band, d in report["input"]["bands"].items():
            if isinstance(d, str):
                lines.append(f"| {band} | {d} | | |")
            else:
                lines.append(f"| {band} | {d['mean_shift_std']:.3f} | {pct(d['outside_1_99'])} | {d['psi']:.4f} |")
        lines += [
            "",
            "About 2% of pixels fall outside a 1-99% range even without any drift. PSI assumes 10% of the training"
            " pixels in each decile bin; an empty bin is counted as 0.01%, so the shares used no longer sum to"
            " exactly 1.",
        ]
    lines += ["", "## Forest scores (U-Net ensemble, CPU)", ""]
    if isinstance(report["scores"], str):
        lines.append(report["scores"].capitalize() + ".")
    else:
        lines += ["| season | forest share (score > 0.5) | share with score 0.25-0.75 |", "|---|---|---|"]
        for season, d in report["scores"].items():
            if isinstance(d, str):
                lines.append(f"| {season} | {d} | |")
            else:
                lines.append(f"| {season} | {pct(d['forest_share'])} | {pct(d['uncertain_share'])} |")
        lines += ["", "A change in forest share between the seasons can be real canopy change, not drift."]
    return "\n".join(lines) + "\n"


def main(aoi, before, after):
    folder = annual.work_dir(aoi, after)
    annual.check_pair(folder, aoi, before, after)
    out_json, out_md, record = folder / "drift.json", folder / "drift.md", folder / "drift_stage.json"
    for path in [out_json, out_md, record]:  # always made again, never an old report left behind
        path.unlink(missing_ok=True)
    gate = json.loads((folder / "gate.json").read_text())
    if gate["status"] not in ("PASS", "INSUFFICIENT_DATA"):
        raise SystemExit(f"stop: gate status {gate['status']}; the drift report needs PASS or INSUFFICIENT_DATA")
    inputs = {"gate.json": folder / "gate.json"}
    report = {"aoi": aoi, "before": before, "after": after, "gate": gate["status"]}

    if isinstance(gate["checks"]["valid_pixels_after"], dict):  # the gate checked a downloaded composite
        model_dir = P.model_dir()
        stats = load_train_stats(model_dir)
        comp = folder / f"{aoi}_{after}_composite.tif"
        bands = P.load_composite(comp)
        valid = valid_pixels(bands)
        report["input"] = {
            "composite": comp.name,
            "bands": {
                b: band_drift(bands[i][valid].astype("float64"), stats["bands"][b]) for i, b in enumerate(P.FILE_BANDS)
            },
        }
        inputs.update({comp.name: comp, TRAIN_STATS: model_dir / TRAIN_STATS})
    else:
        report["input"] = "not made: no composite was downloaded"

    if gate["status"] == "PASS":
        if not (folder / "predict_cpu.json").is_file():
            raise SystemExit(f"stop: no CPU prediction record in {folder}: run predict_pair.py first")
        made = json.loads((folder / "predict_cpu.json").read_text())["outputs"]
        report["scores"] = {}
        for season in [before, after]:
            path = folder / f"{aoi}_{season}_forest_prob.tif"
            if made.get(path.name) != P.sha256(path):
                raise SystemExit(f"stop: {path.name} is not the map of the CPU prediction: run predict_pair.py again")
            with rasterio.open(path) as src:
                report["scores"][season] = score_drift(src.read(1))
            inputs[path.name] = path
    else:
        report["scores"] = "not made: no maps for this year"

    out_json.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    out_md.write_text(markdown(report), encoding="utf-8")
    annual.write_record(record, inputs, {"expected": EXPECTED, "floor": FLOOR}, [out_json, out_md])
    print(f"drift report: saved {out_json.name} and {out_md.name} (numbers are in the files only)")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: drift_report.py <aoi> <before> <after>")
    main(*sys.argv[1:])
