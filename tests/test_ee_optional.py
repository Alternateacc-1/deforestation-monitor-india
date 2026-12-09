"""Earth Engine is optional: the project id comes only from EE_PROJECT, and scripts that need it stop clearly."""

import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]  # the code under test, not the data root
DATA = REPO / "scripts" / "data"
EE_SCRIPTS = ["make_manifest.py", "export_dynamic_world.py"]


def test_no_project_id_in_code():
    for name in EE_SCRIPTS:
        code = (DATA / name).read_text(encoding="utf-8")
        # no string literal passed as the project, and EE_PROJECT only read from the environment
        assert not re.search(r"project\s*=\s*[\"']", code), name
        assert re.search(r"EE_PROJECT = os\.environ\.get\(\"EE_PROJECT\"", code), name


def test_stops_without_ee_project():
    env = {k: v for k, v in os.environ.items() if k != "EE_PROJECT"}
    env["PYTHONPATH"] = str(REPO / "src")
    run = subprocess.run(
        [sys.executable, str(DATA / "export_dynamic_world.py"), "t1", "hasdeo_large"],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert run.returncode == 1
    assert "set EE_PROJECT" in run.stderr


def test_manifest_dw_optional():
    # the manifest needs data files and a STAC search, so only its no-EE branch is checked, in the code
    code = (DATA / "make_manifest.py").read_text(encoding="utf-8")
    assert not re.search(r"^import ee", code, flags=re.M)
    assert '"not recorded in this run (no Earth Engine access)"' in code
