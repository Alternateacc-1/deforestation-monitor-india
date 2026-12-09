"""scripts/check_locks.py: on this repository (downloads the Windows lock), and on small made-up pin files."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_locks", REPO / "scripts" / "check_locks.py")
check_locks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_locks)


def write(folder: Path, name: str, text: str) -> None:
    (folder / name).parent.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(text, encoding="utf-8")


def test_repository_locks_agree():
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    script = REPO / "scripts" / "check_locks.py"
    out = subprocess.run([sys.executable, str(script), str(REPO)], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr


def test_changed_windows_lock_stops(monkeypatch):
    class Changed:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b"numpy==2.5.4\n"

    monkeypatch.setattr(check_locks.urllib.request, "urlopen", lambda url, timeout: Changed())
    with pytest.raises(SystemExit, match="sha256"):
        check_locks.windows_lock(REPO)


def test_subset_build_tags_and_patched_tooling_pass(tmp_path):
    windows = check_locks.parse_pins("numpy==2.5.4\ntorch==2.11.0+cu128\nfilelock==4.2.4\npywin32==312\n")
    write(tmp_path, "requirements-cpu.txt", "# comment\nNumPy==2.5.4\nfilelock==4.3.0\nruff==0.17.6\n")
    write(tmp_path, "docker/torch-cpu.txt", "torch==2.15.0+cpu --hash=sha256:00ff\n")
    assert check_locks.check(tmp_path, windows) == (2, [])


def test_changed_pin_fails(tmp_path):
    windows = check_locks.parse_pins("numpy==2.5.4\ntorch==2.11.0+cu128\n")
    write(tmp_path, "requirements-cpu.txt", "numpy==2.5.5\n")
    write(tmp_path, "docker/torch-cpu.txt", "torch==2.13.0+cpu\n")
    checked, problems = check_locks.check(tmp_path, windows)
    assert checked == 2
    assert "requirements-cpu.txt: numpy 2.5.5: the Windows lock has 2.5.4" in problems
    assert "docker/torch-cpu.txt: torch 2.13.0: the documented patched version is 2.15.0" in problems


def test_patched_tooling_only_at_the_documented_version(tmp_path):
    write(tmp_path, "requirements-cpu.txt", "setuptools==80.0.0\n")
    _, problems = check_locks.check(tmp_path, check_locks.parse_pins("setuptools==78.1.0\n"))
    assert len(problems) == 1 and "documented patched version is 84.2.1" in problems[0]


def test_no_linux_file_found(tmp_path):
    assert check_locks.check(tmp_path, check_locks.parse_pins("numpy==2.5.4\n")) == (0, [])
