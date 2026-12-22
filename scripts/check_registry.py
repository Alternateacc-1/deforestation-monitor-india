"""The model registry, models/registry.json: write its page, or check it against the published releases.

Usage:
  python scripts/check_registry.py --write              write models/README.md from the registry
  python scripts/check_registry.py                      check the registry against the releases (network)
  python scripts/check_registry.py --downloads <folder> also check md5 and sha256 of downloaded release files in
                                                        <folder>/<tag>/ (as release-check.yml downloads them)
Python standard library only. The online check reads fixed release tags only (those named in the registry), never a
list of releases. The offline checks are in tests/test_registry.py.
"""

import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

REPO = "Alternateacc-1/deforestation-monitor-india"
ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "models" / "registry.json"
PAGE = ROOT / "models" / "README.md"
DOWNLOAD = f"https://github.com/{REPO}/releases/download"
TAG_REF = f"https://api.github.com/repos/{REPO}/git/ref/tags/"


def load(path=REGISTRY):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def results_rows(text):
    """(table, first cell, whole row) of every row of the two tables in docs/RESULTS.md."""
    rows, table = [], None
    for line in text.splitlines():
        if line.startswith("## "):
            table = line[3:].strip()
        elif line.startswith("| ") and not line.startswith("|---"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cells[0] not in ("what was measured", "result"):  # the header rows
                rows.append((table, cells[0], cells))
    return rows


# --- the page -----------------------------------------------------------------------------------------------------


def cell(text):
    return text.replace("|", "\\|")


def page(reg):
    """Text of models/README.md: what the registry says, in tables, and the lineage as a diagram."""
    models = {m["id"]: m for m in reg["models"]}
    v2 = models["models-v2"]
    out = [
        "# Which model is this?",
        "",
        "Made from [`registry.json`](registry.json) by `scripts/check_registry.py --write`; do not edit by hand.",
        "The registry is the one record of which model made which map and which result. Every hash in it is also in a",
        "committed file or a release file, and `tests/test_registry.py` compares them. The numbers themselves are in",
        "[`docs/RESULTS.md`](../docs/RESULTS.md).",
        "",
        "## Models",
        "",
        "| model | status | what it is |",
        "|---|---|---|",
    ]
    for m in reg["models"]:
        name = (
            f"[`{m['id']}`](https://github.com/{REPO}/releases/tag/{m['id']})"
            if m["status"] != "not released"
            else f"`{m['id']}`"
        )
        out.append(f"| {name} | {m['status']} | {cell(m['what'])} |")
    out += ["", "Status words: " + "; ".join(f"{k}: {v}" for k, v in reg["status_words"].items()) + ".", ""]

    out += ["## Lineage", "", "```mermaid", "flowchart LR"]
    # all three model sets were fitted on the same two composites and their labels
    out += [f'  {node(d["file"])}["{d["file"]}<br>{d["release"]}"]' for d in v2["training"]["data"]]
    out.append('  L["labels (Dynamic World + ESA WorldCover)"]')
    inputs = [node(d["file"]) for d in v2["training"]["data"]] + ["L"]
    for m in reg["models"]:
        out.append(f'  {" & ".join(inputs)} --> {node(m["id"])}["{m["id"]} ({m["status"]})"]')
    for mp in reg["maps"]:
        for mid in mp["models"]:
            out.append(f'  {node(mid)} --> {node(mp["id"])}["{mp["id"]}"]')
    out += ["```", ""]

    out += [
        "## Which model and map is behind each result",
        "",
        "Rows as in `docs/RESULTS.md`, where each row also names its script and reference files.",
        "",
        "| table | result | model | map |",
        "|---|---|---|---|",
    ]
    for r in reg["results"]:
        model = ", ".join(f"`{x}`" for x in r["models"]) or "none (no model)"
        mp = ", ".join(f"`{x}`" for x in r["maps"]) or "-"
        out.append(f"| {r['table']} | {cell(r['row'])} | {model} | {mp} |")
    out += [
        "",
        "## Maps behind the accuracy numbers",
        "",
        "| map | file | sha256 | status | recorded in |",
        "|---|---|---|---|---|",
    ]
    for mp in reg["maps"]:
        sha = f"`{mp['sha256']}`" if mp["sha256"] else "not recorded"
        out.append(
            f"| `{mp['id']}`: {cell(mp['what'])} | `{mp['file']}` | {sha} | {mp['status']} | `{mp['recorded_in']}` |"
        )
    notes = [f"- `{mp['id']}`: {mp['note']}" for mp in reg["maps"] if mp.get("note")]
    out += ["", *notes, ""]

    t = v2["training"]
    out += [
        "## models-v2",
        "",
        f"Release [`models-v2`](https://github.com/{REPO}/releases/tag/models-v2) at commit "
        f"`{v2['release']['commit']}`; model card [`MODEL_CARD.md`](../MODEL_CARD.md).",
        "",
        "| file | role | sha256 | md5 on the training machine |",
        "|---|---|---|---|",
    ]
    for f in v2["files"]:
        md5 = f"`{f['md5']}`" if f.get("md5") else "-"
        out.append(f"| `{f['name']}` | {f['role']} | `{f['sha256']}` | {md5} |")
    out += ["", "Parts:", ""]
    out += [f"- `{p['name']}`: {p['what']} ({', '.join(f'`{x}`' for x in p['files'])})" for p in v2["parts"]]
    out += ["", "Training data:", ""]
    out += [
        f"- `{d['file']}` ({d['season']}, release `{d['release']}`): sha256 `{d['sha256']}`, md5 `{d['md5']}`"
        for d in t["data"]
    ]
    out += [f"- `{f['file']}` ({f['season']}): md5 `{f['md5']}`" for f in t["labels"]["files"]]
    out += [f"- Labels: {t['labels']['note']} Rule: {t['labels']['rule']}; script `{t['labels']['script']}`.", ""]
    c = t["code"]
    out += [
        "Code:",
        "",
        f"- Public: commit `{c['public']['commit']}`, " + ", ".join(f"`{x}`" for x in c["public"]["files"]) + ".",
    ]
    out += [f"- As run, {a['models']}: commit `{a['commit']}` ({a['note']})." for a in c["as_run"]]
    out += [f"- {c['difference']}", ""]
    e = t["encoder"]
    out += [
        f"Environment: `{t['environment']['file']}` (release `{t['environment']['release']}`).",
        "",
        f"Encoder: {e['weights']}, {e['source']}, revision `{e['revision']}`; licence: {e['licence']}.",
        "",
        f"Yearly runs: {v2['yearly_use']}",
        "",
        "## Check a download",
        "",
        "```bash",
        "t=models-v2   # or composites-v1",
        f"u={DOWNLOAD}/$t",
        "mkdir $t && cd $t && curl -fsSLO $u/SHA256SUMS",
        "awk '{print $2}' SHA256SUMS | xargs -I{} curl -fsSLO $u/{}",
        "sha256sum --check --strict SHA256SUMS",
        "```",
        "",
        "`release-check.yml` does the same on GitHub, compares the md5 with the training machine's manifest, and runs",
        "`scripts/check_registry.py` against the releases.",
        "",
    ]
    return "\n".join(out)


def node(name):
    return "n" + re.sub(r"\W", "_", name)


# --- the online check ---------------------------------------------------------------------------------------------


def get(url):
    with urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "registry-check"}), timeout=120
    ) as r:
        return r.read()


def sums(text):
    return {name.lstrip("*"): h for h, name in (line.split(maxsplit=1) for line in text.splitlines() if line.strip())}


def check_online(reg):
    """Problems found by comparing the registry with the releases of its own tags (empty list: all agree)."""
    problems = []
    v2 = next(m for m in reg["models"] if m["id"] == "models-v2")
    tags = {"models-v2": v2["release"]["commit"]}
    published = sums(get(f"{DOWNLOAD}/models-v2/SHA256SUMS").decode())
    if published != {f["name"]: f["sha256"] for f in v2["files"]}:
        problems.append("models-v2: SHA256SUMS differs from the registry")
    composites = sums(get(f"{DOWNLOAD}/composites-v1/SHA256SUMS").decode())
    for d in v2["training"]["data"]:
        if composites.get(d["file"]) != d["sha256"]:
            problems.append(f"composites-v1: {d['file']} differs from the registry")
    for mp in reg["maps"]:
        for tag in mp["releases"]:
            if sums(get(f"{DOWNLOAD}/{tag}/SHA256SUMS").decode()).get(mp["file"]) != mp["sha256"]:
                problems.append(f"{tag}: {mp['file']} differs from the registry")
        if "run" in mp:
            run = mp["run"]
            manifest = json.loads(get(f"{DOWNLOAD}/{run['release']}/run_manifest.json"))
            if (manifest["code"]["commit"], manifest["image"]) != (run["commit"], run["image"]):
                problems.append(f"{run['release']}: commit or image differs from the registry")
            used = manifest["models"]["files_sha256"]
            unets = {n for n in published if n.startswith("unet_")} | {"model_stats_v2.json"}
            if (
                manifest["models"]["release"] != "models-v2"
                or not unets <= set(used)
                or any(published.get(n) != h for n, h in used.items())
            ):
                problems.append(f"{run['release']}: its models are not the models-v2 files")
            tags[run["release"]] = run["commit"]
    for tag, commit in tags.items():
        ref = json.loads(get(TAG_REF + tag))["object"]
        if (ref["type"], ref["sha"]) != ("commit", commit):
            problems.append(f"{tag}: the tag points at {ref['sha']}, not {commit}")
    return problems


def check_downloads(reg, folder):
    """md5 and sha256 of downloaded files in <folder>/<tag>/ against the registry (each file must be there)."""
    problems = []
    v2 = next(m for m in reg["models"] if m["id"] == "models-v2")
    wanted = [("models-v2", f["name"], f["sha256"], f.get("md5")) for f in v2["files"]]
    wanted += [(d["release"], d["file"], d["sha256"], d["md5"]) for d in v2["training"]["data"]]
    for tag, name, sha, md5 in wanted:
        data = (Path(folder) / tag / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha or (
            md5 and hashlib.md5(data, usedforsecurity=False).hexdigest() != md5
        ):
            problems.append(f"{tag}/{name}: sha256 or md5 differs from the registry")
    return problems


def main(argv):
    reg = load()
    if argv == ["--write"]:
        PAGE.write_text(page(reg), encoding="utf-8", newline="\n")
        print(f"wrote {PAGE.relative_to(ROOT)}")
        return
    if argv and (len(argv) != 2 or argv[0] != "--downloads"):
        raise SystemExit(__doc__)
    try:
        problems = check_online(reg) + (check_downloads(reg, argv[1]) if argv else [])
    except (OSError, KeyError, ValueError) as e:  # an HTTP error, a missing file or an unexpected answer
        problems = [f"could not finish the check: {e!r}"]
    for p in problems:
        print(f"stop: {p}", file=sys.stderr)
    if problems:
        raise SystemExit(1)
    print("registry agrees with the releases" + (" and the downloaded files" if argv else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
