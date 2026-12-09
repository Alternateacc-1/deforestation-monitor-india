"""scripts/check_locks.py: on this repository, and on small made-up pin files."""

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def run(folder: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    script = REPO / "scripts" / "check_locks.py"
    return subprocess.run([sys.executable, str(script), str(folder)], env=env, capture_output=True, text=True)


def write(folder: Path, name: str, text: str) -> None:
    (folder / name).parent.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(text, encoding="utf-8")


def test_repository_locks_agree():
    out = run(REPO)
    assert out.returncode == 0, out.stdout + out.stderr


def test_subset_build_tags_and_patched_tooling_pass(tmp_path):
    write(tmp_path, "requirements.lock.txt", "numpy==2.5.4\ntorch==2.11.0+cu128\nfilelock==4.2.4\npywin32==312\n")
    write(tmp_path, "requirements-cpu.txt", "# comment\nNumPy==2.5.4\nfilelock==4.3.0\nruff==0.17.6\n")
    write(tmp_path, "docker/torch-cpu.txt", "torch==2.15.0+cpu --hash=sha256:00ff\n")
    out = run(tmp_path)
    assert out.returncode == 0, out.stdout
    assert "2 file(s) checked" in out.stdout


def test_changed_pin_fails(tmp_path):
    write(tmp_path, "requirements.lock.txt", "numpy==2.5.4\ntorch==2.11.0+cu128\n")
    write(tmp_path, "requirements-cpu.txt", "numpy==2.5.5\n")
    write(tmp_path, "docker/torch-cpu.txt", "torch==2.13.0+cpu\n")
    out = run(tmp_path)
    assert out.returncode == 1
    assert "numpy 2.5.5: the Windows lock has 2.5.4" in out.stdout
    assert "torch 2.13.0: the documented patched version is 2.15.0" in out.stdout


def test_patched_tooling_only_at_the_documented_version(tmp_path):
    write(tmp_path, "requirements.lock.txt", "setuptools==78.1.0\n")
    write(tmp_path, "requirements-cpu.txt", "setuptools==80.0.0\n")
    out = run(tmp_path)
    assert out.returncode == 1 and "documented patched version is 84.2.1" in out.stdout


def test_no_linux_file_fails(tmp_path):
    write(tmp_path, "requirements.lock.txt", "numpy==2.5.4\n")
    assert run(tmp_path).returncode == 1
