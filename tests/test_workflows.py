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


def settings(tmp_path, year, mode, schedule_year=None):
    """Run the Settings step of annual.yml in bash for a manual run from main (or a scheduled one in schedule_year)."""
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
    script = step["run"]
    if schedule_year:
        # a scheduled run takes the year from `date -u +%Y`; a shell function named date prints the year we want
        # (a function wins over every PATH entry, also where Git Bash puts /usr/bin first)
        env.update(GITHUB_EVENT_NAME="schedule", YEAR_INPUT="")
        script = f"date() {{ echo {schedule_year}; }}\n" + script
    cmd = [BASH, "-eo", "pipefail", "-c", script]
    return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)


@pytest.mark.skipif(BASH is None, reason="no bash found")
@pytest.mark.parametrize("year, mode", [(2028, "pilot"), (2028, "audit"), (2029, "audit")])
def test_hasdeo_from_2028_stops_before_any_download(tmp_path, year, mode):
    # pilot and audit runs wait until the lines of the 2027 re-test are written
    r = settings(tmp_path, year, mode)
    assert r.returncode == 1
    assert "stop: from 2028 the Hasdeo pilot and audit runs wait for the 2027 re-test lines" in r.stderr
    assert not (tmp_path / "env").exists()


@pytest.mark.skipif(BASH is None, reason="no bash found")
@pytest.mark.parametrize("mode", ["pilot", "audit"])
def test_a_hasdeo_run_of_2027_passes_the_settings(tmp_path, mode):
    # the shared layer passed a dry run on the runner, so the 2027 runs are no longer refused
    r = settings(tmp_path, 2027, mode)
    assert r.returncode == 0, r.stderr
    assert "YEAR=2027" in (tmp_path / "env").read_text().splitlines()


@pytest.mark.skipif(BASH is None, reason="no bash found")
@pytest.mark.parametrize("year", [2027, 2028])
def test_a_hasdeo_dry_run_from_2027_passes_the_settings(tmp_path, year):
    # synthetic inputs only; make_release.py still stops a run from 2028 until the re-test lines are written
    r = settings(tmp_path, year, "dry")
    assert r.returncode == 0, r.stderr
    assert f"YEAR={year}" in (tmp_path / "env").read_text().splitlines()


@pytest.mark.skipif(BASH is None, reason="no bash found")
def test_the_scheduled_hasdeo_run_of_2027_passes_the_settings(tmp_path):
    r = settings(tmp_path, None, "audit", schedule_year=2027)
    assert r.returncode == 0, r.stderr
    assert "YEAR=2027" in (tmp_path / "env").read_text().splitlines()


@pytest.mark.skipif(BASH is None, reason="no bash found")
def test_the_scheduled_hasdeo_run_of_2028_stops(tmp_path):
    r = settings(tmp_path, None, "audit", schedule_year=2028)
    assert r.returncode == 1
    assert "stop: from 2028 the Hasdeo pilot and audit runs wait for the 2027 re-test lines" in r.stderr
    assert not (tmp_path / "env").exists()


@pytest.mark.skipif(BASH is None, reason="no bash found")
def test_a_scheduled_run_takes_the_year_from_the_date(tmp_path):
    # control for the test above: the stub date is the one used
    r = settings(tmp_path, None, "audit", schedule_year=2026)
    assert r.returncode == 0, r.stderr
    assert "YEAR=2026" in (tmp_path / "env").read_text().splitlines()


@pytest.mark.skipif(BASH is None, reason="no bash found")
@pytest.mark.parametrize("mode", ["dry", "pilot", "audit"])
def test_a_2026_run_passes_the_settings(tmp_path, mode):
    # the validation labels are committed, so audit-2026-hasdeo is no longer refused
    r = settings(tmp_path, 2026, mode)
    assert r.returncode == 0, r.stderr
    assert "YEAR=2026" in (tmp_path / "env").read_text().splitlines()


def annual_step(name):
    return next(s for s in load(WORKFLOWS / "annual.yml")["jobs"]["run"]["steps"] if s.get("name") == name)


def test_the_audit_issue_step_runs_after_a_later_check_fails():
    names = [s.get("name") for s in load(WORKFLOWS / "annual.yml")["jobs"]["run"]["steps"]]
    assert names.index("Publish") < names.index("Check the tag") < names.index("Audit issue")
    cond = annual_step("Audit issue")["if"]
    assert "always()" in cond and "steps.publish.outcome == 'success'" in cond and "env.MODE != 'pilot'" in cond
    assert "git/ref/tags" not in annual_step("Publish")["run"]


# a stand-in for gh: logs every call; the release lookup answers with GH_RELEASE ("<draft> <tag>")
GH_STUB = """#!/usr/bin/env bash
echo "$*" >> "$GH_LOG"
if [ "$1" = api ] && [[ $2 == repos/*/releases/* ]] && [ "$#" -eq 4 ]; then echo "$GH_RELEASE"; fi
"""


def clean_up(tmp_path, release, issue):
    """Run the clean-up step of an audit run whose release is 42, with a stub gh; returns the gh calls."""
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "gh").write_text(GH_STUB, newline="\n")
    (stub / "gh").chmod(0o755)
    log = tmp_path / "gh.log"
    env = {
        **os.environ,
        "PATH": str(stub) + os.pathsep + os.environ["PATH"],
        "GH_LOG": log.as_posix(),
        "GH_RELEASE": release,
        "MODE": "audit",
        "AOI": "hasdeo_large",
        "YEAR": "2027",
        "TAG": "audit-2027-hasdeo",
        "RELEASE_ID": "42",
        "ISSUE": issue,
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_REPOSITORY": "owner/repo",
        "GITHUB_RUN_ID": "1",
    }
    cmd = [BASH, "-eo", "pipefail", "-c", annual_step("Clean up after a failure")["run"]]
    r = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    calls = log.read_text().splitlines()
    assert any(c.startswith("api repos/owner/repo/releases/42 --jq") for c in calls)  # the release state was read
    return calls


def failure_issue(calls):
    issue = [c for c in calls if c.startswith("issue create")]
    assert len(issue) == 1
    return issue[0]


def touched(calls):
    return [c for c in calls if "DELETE" in c or "PATCH" in c or "release delete" in c]


@pytest.mark.skipif(BASH is None, reason="no bash found")
@pytest.mark.parametrize("issue", ["failure", "cancelled"])
def test_a_published_audit_without_its_issue_gets_a_loud_failure_issue(tmp_path, issue):
    # the publish worked, then the audit issue step failed or was cancelled
    calls = clean_up(tmp_path, "false audit-2027-hasdeo", issue)
    body = failure_issue(calls)
    assert "Release: published." in body and "Audit issue: not opened; if the release is published, open it" in body
    assert not touched(calls)  # a published audit release is never touched


@pytest.mark.skipif(BASH is None, reason="no bash found")
def test_a_published_audit_whose_tag_check_failed_says_its_issue_is_there(tmp_path):
    # the publish worked, the tag check failed, the audit issue step (always run after a publish) opened the issue
    calls = clean_up(tmp_path, "false audit-2027-hasdeo", "success")
    body = failure_issue(calls)
    assert "Release: published." in body and "Audit issue: opened or already there." in body
    assert not touched(calls)


@pytest.mark.skipif(BASH is None, reason="no bash found")
def test_an_unreadable_release_state_is_unknown(tmp_path):
    calls = clean_up(tmp_path, "", "skipped")
    body = failure_issue(calls)
    assert "Release: unknown." in body and "open it by hand" in body
    assert not touched(calls)


@pytest.mark.skipif(BASH is None, reason="no bash found")
def test_an_audit_draft_is_deleted(tmp_path):
    calls = clean_up(tmp_path, "true audit-2027-hasdeo", "skipped")
    body = failure_issue(calls)
    assert "Release: draft." in body and "Audit issue: not opened (nothing published)." in body
    assert touched(calls) == ["api --method DELETE repos/owner/repo/releases/42"]


def test_the_job_summary_names_every_release_check():
    text = (WORKFLOWS / "annual.yml").read_text(encoding="utf-8")
    written = set(re.findall(r'echo "([^"]+)" >> "\$RUNNER_TEMP/checks.txt"', text))
    summary = annual_step("Job summary")["run"]
    listed = set(re.findall(r'"([^"$]+)"', " ".join(re.findall(r"checks\+?=\((.*)\)", summary))))
    assert len(written) == 13
    assert written == listed


@pytest.mark.skipif(BASH is None, reason="no bash found")
@pytest.mark.parametrize("mode", ["pilot", "dry", "audit"])
def test_the_job_summary_lists_the_checks_of_each_mode(tmp_path, mode):
    first = ["tag not used before", "models sha256", "run finished", "run manifest (commit, clean, tag, dry run)"]
    first += ["one draft with this tag", "files uploaded", "draft, pre-release flag, target commit", "file names"]
    more = {
        "pilot": [],
        "dry": [
            "published",
            "tag at this commit",
            "issue body built (dry run, nothing opened)",
            "release and tag deleted",
        ],
        "audit": ["published", "tag at this commit", "audit issue"],
    }[mode]
    (tmp_path / "checks.txt").write_text("models sha256\n")
    summary = tmp_path / "summary.md"
    env = {**os.environ, "MODE": mode, "RUNNER_TEMP": tmp_path.as_posix(), "GITHUB_STEP_SUMMARY": summary.as_posix()}
    env.pop("FOLDER", None)  # no run folder: the step reads no gate or SHA256SUMS
    cmd = [BASH, "-eo", "pipefail", "-c", annual_step("Job summary")["run"]]
    r = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout == ""
    text = summary.read_text()
    listed = re.findall(r"^- (.+): (pass|not passed)$", text, re.M)
    assert [name for name, _ in listed] == first + more
    assert [name for name, result in listed if result == "pass"] == ["models sha256"]
