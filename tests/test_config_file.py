"""CFG-1: every runtime setting comes from configuration.json, then AUTOML_* environment variables."""
import importlib
import json

import pytest
from fastapi.testclient import TestClient

import settings


@pytest.fixture
def clean_env(monkeypatch):
    for k in list(__import__("os").environ):
        if k.startswith("AUTOML_"):
            monkeypatch.delenv(k)
    return monkeypatch


def write(tmp_path, data):
    f = tmp_path / "configuration.json"
    f.write_text(json.dumps(data))
    return f


def test_defaults_without_a_file(clean_env, tmp_path):
    s = settings.load(tmp_path / "missing.json")
    assert s["host"] == "127.0.0.1" and s["max_jobs"] == 1 and s["max_upload_mb"] == 200
    assert s["storage_dir"] == settings.CODE_ROOT / "storage"


def test_file_then_env_precedence(clean_env, tmp_path):
    f = write(tmp_path, {"max_upload_mb": 50, "max_jobs": 2, "cors_origins": ["http://a.example"]})
    s = settings.load(f)
    assert (s["max_upload_mb"], s["max_jobs"], s["cors_origins"]) == (50, 2, ["http://a.example"])
    clean_env.setenv("AUTOML_MAX_JOBS", "3")
    clean_env.setenv("AUTOML_CORS_ORIGINS", "http://b.example, http://c.example")
    s = settings.load(f)
    assert s["max_jobs"] == 3 and s["max_upload_mb"] == 50
    assert s["cors_origins"] == ["http://b.example", "http://c.example"]


def test_storage_and_data_dirs_from_file(clean_env, tmp_path):
    f = write(tmp_path, {"storage_dir": "store", "data_dirs": ["inputs", "/srv/shared"]})
    s = settings.load(f)
    # relative paths are relative to the configuration file's folder
    assert s["storage_dir"] == (tmp_path / "store").resolve()
    assert s["data_dirs"] == [(tmp_path / "inputs").resolve(), settings.Path("/srv/shared").resolve()]
    assert s["users_file"] == (tmp_path / "store/users.json").resolve()   # follows the storage folder


def test_unknown_key_refused(clean_env, tmp_path):
    with pytest.raises(settings.SettingsError, match="max_upload_megabytes"):
        settings.load(write(tmp_path, {"max_upload_megabytes": 5}))


def test_wrong_type_refused(clean_env, tmp_path):
    with pytest.raises(settings.SettingsError, match="max_jobs"):
        settings.load(write(tmp_path, {"max_jobs": "two"}))
    clean_env.setenv("AUTOML_PORT", "eighty")
    with pytest.raises(settings.SettingsError, match="AUTOML_PORT"):
        settings.load(tmp_path / "missing.json")


def test_broken_json_is_explained(clean_env, tmp_path):
    f = tmp_path / "configuration.json"
    f.write_text("{max_jobs: 2")
    with pytest.raises(settings.SettingsError, match="not valid JSON"):
        settings.load(f)


def test_server_uses_the_file(clean_env, tmp_path):
    f = write(tmp_path, {"storage_dir": "s2", "max_upload_mb": 7})
    clean_env.setenv("AUTOML_CONFIG", str(f))
    import app.main
    m = importlib.reload(app.main)
    assert m.STORAGE == (tmp_path / "s2").resolve() and (tmp_path / "s2/datasets").is_dir()
    assert TestClient(m.app).get("/api/health").json()["max_upload_mb"] == 7


def test_example_file_is_complete_and_valid(clean_env):
    example = settings.CODE_ROOT / "configuration.example.json"
    data = json.loads(example.read_text())
    assert set(data) - {"_comment"} == set(settings.DEFAULTS)
    settings.load(example)


def test_servers_report_the_package_version(make_client):
    """One version number, in pyproject.toml: the API docs of both servers show it."""
    import tomllib
    from conftest import ROOT
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    assert make_client().get("/openapi.json").json()["info"]["version"] == version
    import app.model_server as ms
    assert ms.app.version == version
