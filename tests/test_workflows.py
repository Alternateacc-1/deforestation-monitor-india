"""Rules every workflow file must keep (read as text and YAML; only the Settings step of annual.yml is run)."""

import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml
from test_annual_run import BASH

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
FILES = sorted(WORKFLOWS.glob("*.yml"))


def load(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def job_permissions(path):
    """Every write grant of every job, as 'scope: level' strings."""
    out = set()
    for job in load(path)["jobs"].values():
        for scope, level in (job.get("permissions") or {}).items():
            out.add(f"{scope}: {level}")
    return out


def test_there_are_workflows():
    names = [p.name for p in FILES]
    assert "annual.yml" in names and "pages.yml" in names


def test_every_action_is_pinned_by_commit():
    for path in FILES:
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.search(r"uses:\s*(\S+)", line)
            if m:
                assert re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", m.group(1)), f"{path.name}: {line.strip()}"


def test_no_permission_at_the_top():
    for path in FILES:
        assert load(path)["permissions"] == {}, path.name


def test_pages_write_only_in_pages_and_contents_write_only_in_annual():
    for path in FILES:
        grants = job_permissions(path)
        assert ("pages: write" in grants) == (path.name == "pages.yml"), path.name
        assert ("contents: write" in grants) == (path.name == "annual.yml"), path.name


def test_the_yearly_run_prints_no_file_size():
    assert "size" not in (WORKFLOWS / "annual.yml").read_text(encoding="utf-8").lower()


def test_pages_follows_the_annual_workflow_by_its_name():
    # workflow_run matches the name: line, not the file name
    pages = load(WORKFLOWS / "pages.yml")
    assert pages[True]["workflow_run"]["workflows"] == [load(WORKFLOWS / "annual.yml")["name"]]


def test_only_dry_runs_are_deleted_and_pilots_never_published():
    steps = {s.get("name"): s for s in load(WORKFLOWS / "annual.yml")["jobs"]["run"]["steps"]}
    publish, delete = steps["Publish"], steps["Delete the dry-run release and its tag"]
    assert "env.MODE != 'pilot'" in publish["if"]
    assert "env.MODE == 'dry'" in delete["if"]
    # the first line of each step is the tag check
    assert "pilot" not in publish["run"].split("\n")[0]
    assert "^dryrun-[0-9]+$" in delete["run"].split("\n")[0]


def settings(tmp_path, year, mode):
    """Run the Settings step of annual.yml in bash for a manual run from main."""
    step = next(s for s in load(WORKFLOWS / "annual.yml")["jobs"]["run"]["steps"] if s.get("name") == "Settings")
    env = {
        **os.environ,
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_ENV": (tmp_path / "env").as_posix(),
        "YEAR_INPUT": str(year),
        "AOI": "hasdeo_large",
        "MODE": mode,
    }
    cmd = [BASH, "-eo", "pipefail", "-c", step["run"]]
    return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)


@pytest.mark.skipif(BASH is None, reason="no bash found")
@pytest.mark.parametrize("year, mode", [(2027, "dry"), (2027, "pilot"), (2028, "audit")])
def test_hasdeo_from_2027_stops_before_any_download(tmp_path, year, mode):
    # the condition of the stop in make_release.py statements(), here for every run
    r = settings(tmp_path, year, mode)
    assert r.returncode == 1
    assert "stop: from 2027 the Hasdeo statements need the validation line" in r.stderr
    assert not (tmp_path / "env").exists()


@pytest.mark.skipif(BASH is None, reason="no bash found")
def test_a_2026_dry_run_passes_the_settings(tmp_path):
    r = settings(tmp_path, 2026, "dry")
    assert r.returncode == 0, r.stderr
    assert "YEAR=2026" in (tmp_path / "env").read_text().splitlines()
