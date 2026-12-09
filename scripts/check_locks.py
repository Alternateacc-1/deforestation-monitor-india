"""Check that the Linux pin files agree with the Windows lock behind the Phase 1 numbers.

A package pinned in both must have the same version (build tags such as +cu128 / +cpu are ignored). A Linux file may
pin fewer packages, or packages the Windows lock does not have. Only the packages in PATCHED may differ, and then
only at the version listed there. Usage: python scripts/check_locks.py [repository folder]
"""

import re
import sys
from pathlib import Path

from defmon.paths import ROOT

WINDOWS = "requirements.lock.txt"
LINUX = ["requirements-cpu.txt", "docker/torch-cpu.txt", "requirements-linux.lock.txt"]
# Newer on purpose (security fixes); the Windows lock stays as it was for Phase 1.
# filelock, setuptools: tooling that cannot change results.
# torch, torchvision: the Phase 2 versions. The Phase 1 U-Net change map rebuilt with them (same fold models, laptop
# GPU) had 0 pixels different from the published one.
PATCHED = {"filelock": "4.3.0", "setuptools": "84.2.1", "torch": "2.15.0", "torchvision": "0.29.2"}


def read_pins(path: Path) -> dict[str, str]:
    """name -> version for every `name==version` line (comments, blank lines and --hash options skipped)."""
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        name, version = line.split()[0].split("==")
        name = re.sub(r"[-_.]+", "-", name).lower()  # PyPI treats Foo_Bar, foo-bar and foo.bar as one name
        pins[name] = version.split("+")[0]
    return pins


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


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    windows = read_pins(root / WINDOWS)
    checked, problems = 0, []
    for name in LINUX:
        if (root / name).exists():  # the Linux lock exists only once CI has frozen it
            checked += 1
            problems += [f"{name}: {p}" for p in compare(windows, read_pins(root / name))]
    for p in problems:
        print(p)
    print(f"{checked} file(s) checked against {WINDOWS}: {len(problems)} problem(s)")
    sys.exit(1 if problems or checked == 0 else 0)
