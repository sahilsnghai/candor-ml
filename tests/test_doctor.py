"""scripts/doctor.py: one line per check, with the command that fixes it, and the exit code."""
import subprocess
import sys

import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import doctor  # noqa: E402
import forecasting  # noqa: E402


@pytest.fixture
def complete(monkeypatch, tmp_path):
    """A set-up with everything installed and downloaded, and no configuration.json."""
    monkeypatch.setattr(doctor, "installed", lambda module: True)
    monkeypatch.setattr(forecasting, "hf_cached", lambda repo: True)
    monkeypatch.setattr(forecasting, "apply_model_cache_dir", lambda: None)
    monkeypatch.setenv("AUTOML_CONFIG", str(tmp_path / "configuration.json"))
    return monkeypatch


def problems(capsys):
    return [line for line in capsys.readouterr().out.splitlines() if not line.startswith("OK ")]


def test_runs_as_a_script():
    done = subprocess.run([sys.executable, str(ROOT / "scripts/doctor.py")], capture_output=True, text=True)
    lines = done.stdout.splitlines()
    assert len(lines) == 7 and done.stderr == ""
    assert done.returncode == int(any(line.startswith("FIX") for line in lines))


def test_exit_code_0_when_all_ok(complete, capsys):
    assert doctor.main() == 0
    assert problems(capsys) == []


@pytest.mark.parametrize("module,name,extra", [
    ("autogluon.timeseries", "Forecasting", "timeseries"), ("timesfm", "Forecasting", "timeseries"),
    ("shap", "SHAP", "shap"), ("mlflow", "MLflow", "tracking")])
def test_a_missing_extra_says_how_to_add_it(complete, capsys, module, name, extra):
    complete.setattr(doctor, "installed", lambda m: m != module)
    assert doctor.main() == 1
    [line] = problems(capsys)
    assert line.startswith(f"FIX  {name}: not installed") and f"uv sync --extra {extra} --inexact" in line


def test_a_missing_library(complete, capsys):
    complete.setattr(doctor, "installed", lambda m: m != "pycaret")
    assert doctor.main() == 1
    [line] = problems(capsys)
    assert "pycaret" in line and "uv sync" in line


def test_wrong_python(complete, capsys):
    complete.setattr(sys, "version_info", (3, 12, 1, "final", 0))
    assert doctor.main() == 1
    [line] = problems(capsys)
    assert "Python 3.12.1" in line and "3.11" in line and "uv sync" in line


def test_models_not_downloaded(complete, capsys):
    complete.setattr(forecasting, "hf_cached", lambda repo: False)
    assert doctor.main() == 1
    [line] = problems(capsys)
    assert "chronos_bolt_small" in line and "scripts/download_models.py" in line


def test_broken_settings_show_the_reason_on_one_line(complete, capsys, tmp_path):
    (tmp_path / "configuration.json").write_text('{"max_jbos": 1}')
    assert doctor.main() == 1
    [line] = problems(capsys)
    assert line.startswith("FIX  Settings:") and "max_jbos" in line


def test_the_extras_exist_in_pyproject():
    import tomllib
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert set(doctor.EXTRAS) <= set(project["optional-dependencies"])
    assert project["requires-python"].startswith(">=" + ".".join(map(str, doctor.PYTHON)))
