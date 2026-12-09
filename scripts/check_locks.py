"""Check that the Linux pin files agree with the Windows environment behind the Phase 1 numbers.

That Windows lock is the release file phase1-windows-environment.txt (release models-v2). It is downloaded and must
match its sha256 in models/models-v2.sha256 before it is used. A package pinned in both must have the same version
(build tags such as +cu128 / +cpu are ignored). A Linux file may pin fewer packages, or packages the Windows lock
does not have. Only the packages in PATCHED may differ, and then only at the version listed there.
Usage: python scripts/check_locks.py [repository folder]
"""

import hashlib
import re
import sys
import urllib.request
from pathlib import Path

from defmon.paths import ROOT
from defmon.predict import read_hash_list

WINDOWS = "phase1-windows-environment.txt"
WINDOWS_URL = f"https://github.com/Alternateacc-1/deforestation-monitor-india/releases/download/models-v2/{WINDOWS}"
LINUX = ["requirements-cpu.txt", "docker/torch-cpu.txt", "requirements-linux.lock.txt"]
# Newer on purpose (security fixes); the Windows lock stays as it was for Phase 1.
# filelock, setuptools: tooling that cannot change results.
# torch, torchvision: the Phase 2 versions. The Phase 1 U-Net change map rebuilt with them (same fold models, laptop
# GPU) had 0 pixels different from the published one.
PATCHED = {"filelock": "4.3.0", "setuptools": "84.2.1", "torch": "2.15.0", "torchvision": "0.29.2"}


def parse_pins(text: str) -> dict[str, str]:
    """name -> version for every `name==version` line (comments, blank lines and --hash options skipped)."""
    pins = {}
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        name, version = line.split()[0].split("==")
        name = re.sub(r"[-_.]+", "-", name).lower()  # PyPI treats Foo_Bar, foo-bar and foo.bar as one name
        pins[name] = version.split("+")[0]
    return pins


def windows_lock(root: Path) -> str:
    """Text of the Windows lock from the release; stops unless its sha256 is the one in models/models-v2.sha256."""
    with urllib.request.urlopen(WINDOWS_URL, timeout=60) as response:
        data = response.read()
    want = read_hash_list(root / "models" / "models-v2.sha256")[WINDOWS]
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        raise SystemExit(f"{WINDOWS}: sha256 {got}, but models/models-v2.sha256 lists {want}")
    return data.decode("utf-8")


def compare(windows: dict[str, str], linux: dict[str, str]) -> list[str]:
    """One line per pin that breaks the rules above."""
    problems = []
    for name, version in sorted(linux.items()):
        if name in PATCHED:
            if version != PATCHED[name]:
                problems.append(f"{name} {version}: the documented patched version is {PATCHED[name]}")
        elif name in windows and version != windows[name]:
            problems.append(f"{name} {version}: the Windows lock has {windows[name]}")
    return problems


def check(root: Path, windows: dict[str, str]) -> tuple[int, list[str]]:
    """Number of Linux files found in `root`, and their problems against the Windows pins."""
    checked, problems = 0, []
    for name in LINUX:
        if (root / name).exists():  # the Linux lock exists only once CI has frozen it
            checked += 1
            text = (root / name).read_text(encoding="utf-8")
            problems += [f"{name}: {p}" for p in compare(windows, parse_pins(text))]
    return checked, problems


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    checked, problems = check(root, parse_pins(windows_lock(root)))
    for p in problems:
        print(p)
    print(f"{checked} file(s) checked against {WINDOWS} (models-v2): {len(problems)} problem(s)")
    sys.exit(1 if problems or checked == 0 else 0)
