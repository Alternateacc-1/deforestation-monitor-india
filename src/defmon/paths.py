"""Repository root, from which data/, outputs/, reference/ and configs/ are found."""

import os
from pathlib import Path


def find_root(start: Path | None = None) -> Path:
    """Return DEFMON_ROOT if set, else the nearest folder at or above `start` (default: cwd) with a pyproject.toml."""
    env = os.environ.get("DEFMON_ROOT")
    if env:
        root = Path(env).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"DEFMON_ROOT={env} is not a folder")
        return root
    here = (start or Path.cwd()).resolve()
    for folder in [here, *here.parents]:
        if (folder / "pyproject.toml").is_file():
            return folder
    raise FileNotFoundError(f"no pyproject.toml in {here} or above: run from inside the repository or set DEFMON_ROOT")


ROOT = find_root()
