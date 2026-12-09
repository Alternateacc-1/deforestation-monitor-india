"""Repository root: DEFMON_ROOT first, else the nearest pyproject.toml at or above the start folder."""

import pytest

from defmon.paths import find_root


def test_env_var_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("DEFMON_ROOT", str(tmp_path))
    assert find_root(tmp_path / "anywhere") == tmp_path.resolve()


def test_env_var_must_be_a_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("DEFMON_ROOT", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError):
        find_root()


def test_searches_upward(tmp_path, monkeypatch):
    monkeypatch.delenv("DEFMON_ROOT", raising=False)
    (tmp_path / "pyproject.toml").write_text("")
    deep = tmp_path / "scripts" / "data"
    deep.mkdir(parents=True)
    assert find_root(deep) == tmp_path.resolve()


def test_error_without_pyproject(tmp_path, monkeypatch):
    monkeypatch.delenv("DEFMON_ROOT", raising=False)
    if any((p / "pyproject.toml").is_file() for p in [tmp_path, *tmp_path.parents]):
        pytest.skip("a pyproject.toml above the temp folder")
    with pytest.raises(FileNotFoundError):
        find_root(tmp_path)
