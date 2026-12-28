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


# ---------------------------------------------------------------- SEC-2: model names in use
def finished_run(store, jid, owner):
    import json
    run = store / "runs" / jid
    (run / "models").mkdir(parents=True)
    (run / "models/model.pkl").write_bytes(b"x")
    (run / "reports").mkdir()
    from app.jobstore import JobStore
    JobStore(store / "automl.db", store / "runs").put({
        "job_id": jid, "name": jid, "status": "completed", "task": "classification", "target": "churn",
        "sort_metric": "F1", "created_at": jid, "test_locked": False, "owner": owner})
    (run / "job.json").write_text(json.dumps({"job_id": jid, "status": "completed", "owner": owner}))


def test_registry_name_belongs_to_first_promoter(make_client, team, tmp_path):
    c = make_client()
    store = tmp_path / "storage"
    finished_run(store, "job_alice", "asha")
    finished_run(store, "job_alice2", "asha")
    finished_run(store, "job_bob", "ravi")
    promote = lambda who, job, name="churn": c.post(f"/api/registry/{name}/promote",   # noqa: E731
                                                     json={"job_id": job}, headers=team[who])
    assert promote("asha", "job_alice").status_code == 200
    r = promote("ravi", "job_bob")                                     # take over asha's name: no
    assert r.status_code == 403 and "asha" in r.json()["detail"]
    assert c.post("/api/registry/churn/retire", headers=team["ravi"]).status_code == 403
    assert promote("asha", "job_alice2").status_code == 200            # the owner may add versions
    assert promote("asha", "job_alice").json()["version"] == 3         # ... and roll back
    reg = {m["name"]: m for m in c.get("/api/registry", headers=team["vic"]).json()}
    assert reg["churn"]["owner"] == "asha" and reg["churn"]["production"]["job_id"] == "job_alice"
    assert promote("boss", "job_bob").status_code == 200               # an admin may (e.g. owner left)
    assert promote("ravi", "job_bob", "ravi-churn").status_code == 200  # another name is free
    assert c.post("/api/registry/churn/retire", headers=team["asha"]).status_code == 200


def test_existing_names_get_their_first_promoter_as_owner(tmp_path):
    """Names promoted before owners existed: the person who promoted version 1 owns them."""
    import sqlite3

    from app.serving import Registry
    db = tmp_path / "automl.db"
    with sqlite3.connect(db) as c:
        c.execute("""CREATE TABLE registry (name TEXT, version INTEGER, job_id TEXT, status TEXT,
                     promoted_by TEXT, promoted_at TEXT, note TEXT, PRIMARY KEY (name, version))""")
        c.executemany("INSERT INTO registry VALUES (?,?,?,?,?,?,?)", [
            ("churn", 1, "j1", "archived", "asha", "t1", None), ("churn", 2, "j2", "production", "ravi", "t2", None)])
    assert Registry(db, tmp_path).owner("churn") == "asha"


def test_feedback_needs_owner_admin_or_key(make_client, team, tmp_path):
    c = make_client()
    store = tmp_path / "storage"
    finished_run(store, "job_alice", "asha")
    assert c.post("/api/registry/churn/promote", json={"job_id": "job_alice"}, headers=team["asha"]).status_code == 200
    from app.serving import Registry
    ids = Registry(store / "automl.db", store / "runs").log(
        "churn", "job_alice", [{"a": 1}, {"a": 2}], pd.DataFrame({"prediction_label": ["yes", "no"]}), 0)
    send = lambda headers: c.post("/api/models/churn/feedback", headers=headers,   # noqa: E731
                                  json={"outcomes": [{"prediction_id": ids[0], "actual": "no"}]})
    assert send(team["ravi"]).status_code == 403                       # another editor: no fake outcomes
    assert send(team["vic"]).status_code == 403
    assert send(team["asha"]).json()["updated"] == 1
    assert send(team["boss"]).json()["updated"] == 1
    # the owner creates a key for her app; anyone logged in who has it may send outcomes
    assert c.post("/api/registry/churn/feedback-key", headers=team["ravi"]).status_code == 403
    key = c.post("/api/registry/churn/feedback-key", headers=team["asha"]).json()["feedback_key"]
    assert send({**team["vic"], "X-Feedback-Key": key}).json()["updated"] == 1
    assert send({**team["ravi"], "X-Feedback-Key": "wrong"}).status_code == 403
    assert c.delete("/api/registry/churn/feedback-key", headers=team["asha"]).status_code == 200
    assert send({**team["vic"], "X-Feedback-Key": key}).status_code == 403   # revoked


# ---------------------------------------------------------------- SEC-3: network default
def test_default_host_is_this_computer_only():
    import settings
    assert settings.DEFAULTS["host"] == "127.0.0.1"


def test_launcher_refuses_open_network_without_login(tmp_path, monkeypatch):
    from app import serve
    monkeypatch.setenv("AUTOML_CONFIG", str(tmp_path / "none.json"))
    monkeypatch.setenv("AUTOML_STORAGE", str(tmp_path / "storage"))
    for k in ("AUTOML_HOST", "AUTOML_INSECURE_NETWORK", "AUTOML_API_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    started = []
    monkeypatch.setattr(serve, "run_uvicorn", lambda **kw: started.append(kw))
    serve.main([])                                                       # default: 127.0.0.1, fine
    assert started[-1]["host"] == "127.0.0.1"
    with pytest.raises(SystemExit) as e:
        serve.main(["--host", "0.0.0.0"])                              # network + no login: refused
    assert "login" in str(e.value).lower() and len(started) == 1
    warned = serve.main(["--host", "0.0.0.0", "--insecure"])           # explicit opt-in: starts, loud warning
    assert started[-1]["host"] == "0.0.0.0" and "WARNING" in warned
    monkeypatch.setenv("AUTOML_API_TOKEN", "s3cret")                   # login on: fine without opt-in
    serve.main(["--host", "0.0.0.0"])
    assert len(started) == 3


def test_requests_from_other_computers_refused_without_login(make_client):
    from fastapi.testclient import TestClient
    c = make_client()
    other = TestClient(c.app, client=("192.168.1.20", 5000))
    r = other.get("/api/jobs")
    assert r.status_code == 403 and "login" in r.json()["detail"].lower()
    assert other.get("/").status_code == 403
    assert TestClient(c.app, client=("127.0.0.1", 5000)).get("/api/jobs").status_code == 200
    assert TestClient(c.app, client=("::1", 5000)).get("/api/jobs").status_code == 200
    # with login switched on, the network is fine (the token protects it)
    c = make_client(AUTOML_API_TOKEN="s3cret")
    assert TestClient(c.app, client=("192.168.1.20", 5000)).get("/api/jobs", headers={"X-API-Key": "s3cret"}).status_code == 200


def test_insecure_banner_flag(make_client):
    from fastapi.testclient import TestClient
    c = make_client()
    assert c.get("/api/health").json()["insecure_network"] is False
    c = make_client(AUTOML_INSECURE_NETWORK="1")
    assert c.get("/api/health").json()["insecure_network"] is True
    assert TestClient(c.app, client=("192.168.1.20", 5000)).get("/api/jobs").status_code == 200   # opted in
    assert c.get("/api/health").json()["container"] is False                  # the banner's Docker wording is off here


def test_docker_refusal_names_the_safe_command(monkeypatch):
    from app import serve
    real_exists = serve.Path.exists
    monkeypatch.setattr(serve.Path, "exists", lambda p: str(p) == "/.dockerenv" or real_exists(p))
    monkeypatch.delenv("AUTOML_INSECURE_NETWORK", raising=False)
    try:
        serve.main(["--host", "0.0.0.0"])
    except SystemExit as e:
        assert "-p 127.0.0.1:8000:8000 -e AUTOML_INSECURE_NETWORK=true" in str(e)
    else:
        raise AssertionError("it started on 0.0.0.0 without login or the opt-in")


# ---------------------------------------------------------------- SEC-4: login cookie and cross-site requests
def test_login_cookie_flags(make_client):
    from fastapi.testclient import TestClient
    c = make_client(AUTOML_API_TOKEN="s3cret")
    r = c.post("/api/auth", json={"token": "s3cret"})
    cookie = r.headers["set-cookie"].lower()
    assert "automl_token=" in cookie and "httponly" in cookie and "samesite=strict" in cookie and "secure" not in cookie
    assert c.get("/api/jobs").status_code == 200                      # the client keeps the cookie
    https = TestClient(c.app, base_url="https://testserver")
    assert "secure" in https.post("/api/auth", json={"token": "s3cret"}).headers["set-cookie"].lower()
    out = c.post("/api/logout")
    assert out.status_code == 200 and "max-age=0" in out.headers["set-cookie"].lower()


def test_cross_origin_post_with_cookie_is_rejected(make_client):
    c = make_client(AUTOML_API_TOKEN="s3cret")
    c.post("/api/auth", json={"token": "s3cret"})
    evil = {"Origin": "http://evil.example"}
    r = c.post("/api/storage/cleanup", params={"days": 1, "dry_run": False}, headers=evil)
    assert r.status_code == 403 and "another web site" in r.json()["detail"]
    assert c.post("/api/jobs/nope/cancel", headers={"Referer": "http://evil.example/page"}).status_code == 403
    assert c.post("/api/jobs/nope/cancel", headers={"Origin": "http://testserver"}).status_code == 404   # same site: fine
    assert c.post("/api/jobs/nope/cancel").status_code == 404           # no Origin (curl, scripts): fine
    assert c.get("/api/jobs", headers=evil).status_code == 200          # reading is not a change
    assert c.post("/api/jobs/nope/cancel", headers={"Origin": "null"}).status_code == 403   # sandboxed page


def test_cross_origin_post_without_login_is_rejected(make_client):
    """Login off: no cookie at all, so SameSite can't help; any web page could otherwise POST a form here."""
    c = make_client()
    evil = {"Origin": "http://localhost:3000"}                         # same "site", other port
    assert c.post("/api/storage/cleanup", params={"days": 1, "dry_run": False}, headers=evil).status_code == 403
    assert upload(c, churn_like(30), headers=evil).status_code == 403
    ok = make_client(AUTOML_CORS_ORIGINS="http://localhost:3000")      # an allowed other site may
    assert ok.post("/api/storage/cleanup", params={"days": 1}, headers=evil).status_code == 200
