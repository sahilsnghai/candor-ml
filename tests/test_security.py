"""Security of the shared server: file paths in settings (SEC-1), model names in use (SEC-2),
network default (SEC-3), login cookie and cross-site requests (SEC-4)."""
import pandas as pd
import pytest

from conftest import churn_like, upload


@pytest.fixture
def team(tmp_path):
    """Users file with an admin, two editors and a viewer; returns name -> headers."""
    from app.users import Users
    users = Users(tmp_path / "storage/users.json")
    tok = {n: users.add(n, r) for n, r in [("boss", "admin"), ("asha", "editor"), ("ravi", "editor"), ("vic", "viewer")]}
    return {n: {"X-API-Key": t} for n, t in tok.items()}


@pytest.fixture
def files(tmp_path):
    """A secret CSV outside every allowed folder, an allowed data folder with a normal CSV, and a symlink
    inside the allowed folder that points at the secret."""
    secret = tmp_path / "secret" / "keys.csv"
    secret.parent.mkdir()
    pd.DataFrame({"tenure": [1, 2], "api_key": ["sk-live-123456", "hunter2"]}).to_csv(secret, index=False)
    data = tmp_path / "data"
    data.mkdir()
    churn_like(80).to_csv(data / "ok.csv", index=False)
    (data / "link.csv").symlink_to(secret)
    return {"secret": secret, "data": data, "ok": data / "ok.csv", "link": data / "link.csv"}


def validate(c, params, headers=None, dataset_id=None):
    body = {"params": params, **({"dataset_id": dataset_id} if dataset_id else {})}
    return c.post("/api/params/validate", json=body, headers=headers or {})


def raw(path):
    return {"data": {"target": "churn", "raw_path": str(path)}}


def join(main_ds, path):
    return {"data": {"target": "churn", "joins": [{"path": str(path), "on": ["tenure"]}]}}


def assert_refused_without_content(r):
    assert r.status_code in (404, 422), r.text
    for leak in ("sk-live", "hunter2", "root:", "##", "api_key", "Its columns"):
        assert leak not in r.text


def test_paths_outside_allowed_folders_are_refused(make_client, files, tmp_path):
    c = make_client(AUTOML_DATA_DIRS=str(files["data"]))
    main = upload(c, churn_like(80)).json()["dataset_id"]
    assert validate(c, raw(files["ok"])).status_code == 200                # inside data_dirs: fine
    outside = [files["secret"],                                            # absolute path
               files["data"] / ".." / "secret" / "keys.csv",              # ../ out of an allowed folder
               files["link"],                                              # symlink inside, file outside
               "/etc/passwd"]
    for path in outside:
        assert_refused_without_content(validate(c, raw(path)))
        assert_refused_without_content(validate(c, join(main, path), dataset_id=main))
    r = validate(c, raw(files["secret"]))
    assert "upload" in r.text.lower()                                      # says what to do instead


def test_other_users_dataset_by_path_is_refused(make_client, team, files):
    c = make_client(AUTOML_DATA_DIRS=str(files["data"]))
    mine = upload(c, churn_like(80), headers=team["ravi"]).json()
    theirs = upload(c, churn_like(80), headers=team["asha"]).json()
    path = theirs["path"]                         # storage/datasets/<asha's id>/data.csv
    assert_refused_without_content(validate(c, raw(path), headers=team["ravi"]))
    assert_refused_without_content(validate(c, join(mine["dataset_id"], path), headers=team["ravi"],
                                            dataset_id=mine["dataset_id"]))
    # ... and by id in the request body (the URL middleware never sees it)
    assert_refused_without_content(validate(c, {"data": {"target": "churn"}}, headers=team["ravi"],
                                            dataset_id=theirs["dataset_id"]))
    r = c.post("/api/train", json={"dataset_id": theirs["dataset_id"], "params": {"data": {"target": "churn"}}},
               headers=team["ravi"])
    assert_refused_without_content(r)
    # the owner may use her own file by path or id
    assert validate(c, raw(path), headers=team["asha"]).status_code == 200
    assert validate(c, {"data": {"target": "churn"}}, headers=team["asha"],
                    dataset_id=theirs["dataset_id"]).status_code == 200


def test_admin_needs_server_setting_for_other_paths(make_client, team, files):
    c = make_client(AUTOML_DATA_DIRS=str(files["data"]))
    assert_refused_without_content(validate(c, raw(files["secret"]), headers=team["boss"]))
    c = make_client(AUTOML_DATA_DIRS=str(files["data"]), AUTOML_ALLOW_ANY_PATH_FOR_ADMINS="1")
    assert validate(c, raw(files["secret"]), headers=team["boss"]).status_code == 200
    assert_refused_without_content(validate(c, raw(files["secret"]), headers=team["asha"]))   # editors still not


def test_cli_still_reads_local_paths(tmp_path, files):
    """The CLI (no server) is not restricted: ingest reads the path given in params.yaml."""
    import subprocess
    import sys

    import yaml
    from conftest import ROOT
    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    params["data"].update(raw_path=str(files["secret"]), target="api_key", drop_columns=[], test_size=0.5,
                          stratify=False)
    run = tmp_path / "run"
    run.mkdir()
    (run / "params.yaml").write_text(yaml.safe_dump(params))
    res = subprocess.run([sys.executable, str(ROOT / "src/ingest.py")], cwd=run, capture_output=True, text=True,
                         env={"PIPELINE_RUN_DIR": str(run), "PATH": "/usr/bin:/bin"})
    assert "Loaded 2 rows" in res.stdout
