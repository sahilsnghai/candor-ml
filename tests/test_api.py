"""API tests that don't train anything: auth, upload limit, target guess, validation, cleanup."""
import io
import json
import os
import time
from pathlib import Path

import pandas as pd

from conftest import churn_like


def csv_bytes(df):
    return io.BytesIO(df.to_csv(index=False).encode())


def upload(client, df, **kw):
    return client.post("/api/datasets", files={"file": ("d.csv", csv_bytes(df), "text/csv")}, **kw)


def xlsx_bytes(**sheets):
    out = io.BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name, index=False)
    return out.getvalue()


def upload_xlsx(client, data, name="d.xlsx", **kw):
    return client.post("/api/datasets", files={"file": (name, data, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")}, **kw)


def test_xlsx_upload_profiles_and_normalizes_to_csv(make_client, tmp_path):
    c = make_client()
    df = churn_like(100)
    r = upload_xlsx(c, xlsx_bytes(Data=df), name="data.XLSX")
    assert r.status_code == 200, r.text
    meta = r.json()
    assert meta["rows"] == 100 and meta["suggested_target"] == "churn"
    assert meta["sheet"] == "Data" and meta["sheets"] == ["Data"]
    folder = tmp_path / "storage/datasets" / meta["dataset_id"]
    pd.testing.assert_frame_equal(pd.read_csv(folder / "data.csv"), df)
    assert sorted(p.name for p in folder.iterdir()) == ["data.csv", "meta.json"]
    report = c.get(f"/api/datasets/{meta['dataset_id']}/checks", params={"target": "churn", "task": "classification"})
    assert report.status_code == 200 and "quality" in report.json()


def test_xlsx_sheet_default_and_named_selection(make_client):
    c = make_client()
    data = xlsx_bytes(First=churn_like(20), Other=churn_like(45))
    default = upload_xlsx(c, data).json()
    assert default["sheet"] == "First" and default["rows"] == 20
    assert default["sheets"] == ["First", "Other"]
    r = upload_xlsx(c, data, params={"sheet": "Other"})
    assert r.status_code == 200 and r.json()["rows"] == 45 and r.json()["sheet"] == "Other"
    invalid = upload_xlsx(c, data, params={"sheet": "Missing"})
    assert invalid.status_code == 400 and "sheet" in invalid.json()["detail"].lower()


def test_xlsx_size_limit_and_invalid_workbooks_leave_no_dataset(make_client, tmp_path):
    c = make_client(AUTOML_MAX_UPLOAD_MB="0.001")
    r = upload_xlsx(c, xlsx_bytes(Data=churn_like(30)))
    assert r.status_code == 413
    assert list((tmp_path / "storage/datasets").iterdir()) == []
    c = make_client()
    broken = upload_xlsx(c, b"not a workbook")
    assert broken.status_code == 400 and "Excel" in broken.json()["detail"]
    old = upload_xlsx(c, b"old binary excel", name="data.xls")
    assert old.status_code == 400 and ".xlsx" in old.json()["detail"]
    assert not list((tmp_path / "storage/datasets").iterdir())


def test_xlsx_expanded_upload_limit(make_client, tmp_path):
    import zipfile
    c = make_client(AUTOML_MAX_UPLOAD_MB="0.01")
    compressed = io.BytesIO()
    with zipfile.ZipFile(compressed, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("xl/worksheets/sheet1.xml", " " * (250 * 1024))
    assert len(compressed.getvalue()) < 0.01 * 1024 * 1024
    response = upload_xlsx(c, compressed.getvalue())
    assert response.status_code == 413 and "expands" in response.json()["detail"]
    assert not list((tmp_path / "storage/datasets").iterdir())


def test_xlsx_empty_sheet_and_csv_sheet_parameter_are_rejected(make_client, tmp_path):
    c = make_client()
    data = xlsx_bytes(Empty=pd.DataFrame(columns=["feature", "target"]))
    r = upload_xlsx(c, data)
    assert r.status_code == 400 and "no data rows" in r.json()["detail"]
    assert upload(c, churn_like(10), params={"sheet": "Other"}).status_code == 400
    assert not list((tmp_path / "storage/datasets").iterdir())


def test_xlsx_prediction_uses_selected_sheet_as_csv(make_client, monkeypatch, tmp_path):
    import subprocess
    import app.main as m
    c = make_client()
    fake_run(tmp_path / "storage", "job_excel", "ds_1", cv=0.6, test_f1=0.6, locked=False)
    model_dir = tmp_path / "storage/runs/job_excel/models"
    model_dir.mkdir()
    (model_dir / "model.pkl").write_bytes(b"")

    def predict_from_csv(cmd, **kw):
        path = Path(cmd[cmd.index("--input") + 1])
        assert path.suffix == ".csv" and not path.with_suffix(".xlsx").exists()
        assert pd.read_csv(path)["feature"].tolist() == [5, 6]
        Path(cmd[cmd.index("--output") + 1]).write_text("prediction_label\nyes\nno\n")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(m.subprocess, "run", predict_from_csv)
    workbook = xlsx_bytes(First=pd.DataFrame({"feature": [1]}), Other=pd.DataFrame({"feature": [5, 6]}))
    r = c.post("/api/jobs/job_excel/predict", params={"sheet": "Other"}, files={"file": ("new.xlsx", workbook)})
    assert r.status_code == 200 and r.json()["rows"] == 2, r.text


def test_no_token_needed_by_default(make_client):
    c = make_client()
    assert c.get("/api/jobs").status_code == 200
    assert c.get("/api/health").json()["auth_required"] is False


def test_token_required_when_set(make_client):
    c = make_client(AUTOML_API_TOKEN="s3cret")
    assert c.get("/api/jobs").status_code == 401
    assert c.get("/api/health").status_code == 200          # UI needs this before login
    assert c.get("/").status_code == 200                     # the page itself loads
    assert c.get("/api/jobs", headers={"X-API-Key": "s3cret"}).status_code == 200
    c.cookies.set("automl_token", "s3cret")
    assert c.get("/api/jobs").status_code == 200
    assert c.post("/api/auth", json={"token": "nope"}).status_code == 401
    assert c.post("/api/auth", json={"token": "s3cret"}).status_code == 200


def test_cors_closed_by_default_and_opt_in(make_client):
    c = make_client()
    r = c.get("/api/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in r.headers
    c = make_client(AUTOML_CORS_ORIGINS="http://ok.example")
    r = c.get("/api/health", headers={"Origin": "http://ok.example"})
    assert r.headers.get("access-control-allow-origin") == "http://ok.example"


def test_upload_size_limit_and_no_leftovers(make_client, tmp_path):
    c = make_client(AUTOML_MAX_UPLOAD_MB="0.01")
    r = upload(c, churn_like(2000))
    assert r.status_code == 413
    assert list((tmp_path / "storage/datasets").iterdir()) == []


def test_target_is_guessed_by_name_not_position(make_client):
    c = make_client()
    df = churn_like(100)
    df["notes"] = "x"      # last column is NOT the target
    meta = upload(c, df).json()
    assert meta["suggested_target"] == "churn"


def test_dataset_leakage_endpoint(make_client):
    c = make_client()
    ds = upload(c, churn_like(500, leak=True)).json()["dataset_id"]
    r = c.get(f"/api/datasets/{ds}/checks", params={"target": "churn", "task": "classification"}).json()
    assert r["suspicious"] == ["refund_amount"]


def test_validate_split_columns(make_client):
    c = make_client()
    ds = upload(c, churn_like(100)).json()["dataset_id"]
    body = {"dataset_id": ds, "params": {"data": {"target": "churn", "split": "group", "group_column": "nope"}}}
    r = c.post("/api/params/validate", json=body)
    assert r.status_code == 422 and "nope" in r.text
    body["params"]["data"]["group_column"] = "customer_id"
    assert c.post("/api/params/validate", json=body).status_code == 200


def test_storage_cleanup_keeps_running_and_in_use(make_client, tmp_path):
    c = make_client()
    store = tmp_path / "storage"
    used = upload(c, churn_like(50)).json()["dataset_id"]
    unused = upload(c, churn_like(50)).json()["dataset_id"]
    for jid, status, ds in [("job_old_done", "completed", None), ("job_running", "running", used)]:
        (store / "runs" / jid).mkdir(parents=True)
        (store / "runs" / jid / "job.json").write_text(json.dumps({"job_id": jid, "status": status, "dataset_id": ds}))
    old = time.time() - 10 * 86400
    for p in list((store / "runs").iterdir()) + list((store / "datasets").iterdir()):
        os.utime(p, (old, old))
    dry = c.post("/api/storage/cleanup", params={"days": 5}).json()
    assert sorted(dry["removed"]) == ["datasets/" + unused, "runs/job_old_done"]
    assert (store / "runs/job_old_done").exists()          # dry run deletes nothing
    c.post("/api/storage/cleanup", params={"days": 5, "dry_run": False})
    assert not (store / "runs/job_old_done").exists()
    assert (store / "runs/job_running").exists() and (store / "datasets" / used).exists()


def test_model_bundle_has_schema_and_cutoff(make_client, tmp_path):
    import zipfile
    c = make_client()
    run = tmp_path / "storage/runs/job_b"
    (run / "models").mkdir(parents=True)
    (run / "job.json").write_text(json.dumps({"job_id": "job_b", "status": "completed", "task": "classification"}))
    (run / "models/model.pkl").write_bytes(b"fake")
    (run / "models/schema.json").write_text(json.dumps({"task": "classification", "threshold": 0.33,
                                                         "positive_label": "yes", "features": []}))
    (run / "params.yaml").write_text("base: {task: classification}\n")
    r = c.get("/api/jobs/job_b/bundle")
    assert r.status_code == 200
    z = zipfile.ZipFile(io.BytesIO(r.content))
    assert sorted(z.namelist()) == ["README.txt", "model.pkl", "params.yaml", "schema.json"]
    readme = z.read("README.txt").decode()
    assert "probability_threshold" in readme and "33%" in readme and "pycaret.classification" in readme
    assert c.get("/api/jobs/nope/bundle").status_code == 404


def fake_run(store, jid, dataset_id, cv, test_f1, locked):
    run = store / "runs" / jid
    (run / "reports").mkdir(parents=True)
    (run / "job.json").write_text(json.dumps({
        "job_id": jid, "name": jid, "status": "completed", "task": "classification", "target": "churn",
        "sort_metric": "F1", "dataset_id": dataset_id, "created_at": jid, "test_locked": locked}))
    (run / "params.yaml").write_text(f"compare: {{fold: {3 if locked else 5}}}\n")
    (run / "reports/metrics.json").write_text(json.dumps({"f1": test_f1}))
    (run / "reports/summary.json").write_text(json.dumps({
        "stages": {"compare": {"F1": cv - 0.02}, "tune": {"F1": cv}}, "test_ci": {"f1": [0.5, 0.7]},
        "fairness": [{"column": "gender"}], "notes": []}))


def test_exam_lock_hides_test_until_unlocked(make_client, tmp_path):
    c = make_client()
    store = tmp_path / "storage"
    fake_run(store, "job_a", "ds_1", cv=0.60, test_f1=0.70, locked=True)
    fake_run(store, "job_b", "ds_1", cv=0.65, test_f1=0.62, locked=False)
    r = c.get("/api/jobs/job_a/results").json()
    assert r["test_locked"] and r["test_scores"] is None and r["cv_score"] == 0.60
    assert "test_ci" not in r["summary"] and "fairness" not in r["summary"]
    assert r["exam_views"] == 1                                   # only job_b shows its exam
    listed = {j["job_id"]: j for j in c.get("/api/jobs").json()}
    assert listed["job_a"]["test_scores"] is None and listed["job_a"]["cv_score"] == 0.60
    cmp = c.get("/api/compare", params={"ids": "job_a,job_b"}).json()
    assert [x["job_id"] for x in cmp["runs"]] == ["job_b", "job_a"]   # best CV first
    assert cmp["runs"][1]["test_scores"] is None and "compare.fold" in cmp["settings_that_differ"]
    c.post("/api/jobs/job_a/unlock-test")
    r = c.get("/api/jobs/job_a/results").json()
    assert not r["test_locked"] and r["test_scores"] == {"f1": 0.70} and r["exam_views"] == 2


def test_dataset_checks_include_data_report(make_client):
    c = make_client()
    df = churn_like(300)
    df = pd.concat([df, df.iloc[:7]])
    ds = upload(c, df).json()["dataset_id"]
    q = c.get(f"/api/datasets/{ds}/checks", params={"target": "churn", "task": "classification"}).json()["quality"]
    assert q["duplicate_rows"] == 7 and set(q["target"]["classes"]) == {"yes", "no"}


def test_users_roles_and_private_data(make_client, tmp_path):
    from app.users import Users
    users = Users(tmp_path / "storage/users.json")
    tok = {n: users.add(n, r) for n, r in [("boss", "admin"), ("asha", "editor"), ("ravi", "editor"), ("vic", "viewer")]}
    assert tok["asha"] not in (tmp_path / "storage/users.json").read_text()      # only hashes are stored
    c = make_client()
    h = lambda n: {"X-API-Key": tok[n]}                                            # noqa: E731
    assert c.get("/api/datasets").status_code == 401
    assert c.get("/api/me", headers=h("vic")).json() == {"name": "vic", "role": "viewer", "auth_enabled": True}
    ds = c.post("/api/datasets", headers=h("asha"),
                files={"file": ("c.csv", csv_bytes(churn_like(60)), "text/csv")}).json()["dataset_id"]
    assert c.get(f"/api/datasets/{ds}", headers=h("asha")).status_code == 200
    assert c.get(f"/api/datasets/{ds}", headers=h("ravi")).status_code == 404       # another editor's data
    assert [d["dataset_id"] for d in c.get("/api/datasets", headers=h("ravi")).json()] == []
    assert c.get(f"/api/datasets/{ds}", headers=h("vic")).status_code == 200        # viewers read everything
    assert c.delete(f"/api/datasets/{ds}", headers=h("vic")).status_code == 403     # ... but change nothing
    assert c.post("/api/datasets", headers=h("vic"),
                  files={"file": ("c.csv", csv_bytes(churn_like(60)), "text/csv")}).status_code == 403
    assert c.post("/api/storage/cleanup", params={"days": 1}, headers=h("asha")).status_code == 403
    assert c.post("/api/storage/cleanup", params={"days": 1}, headers=h("boss")).status_code == 200
    assert c.delete(f"/api/datasets/{ds}", headers=h("boss")).status_code == 200    # admin may


def test_registry_promote_requires_finished_unlocked_run_and_retire_rules(make_client, tmp_path):
    c = make_client()
    store = tmp_path / "storage"
    fake_run(store, "job_r", "ds_1", cv=0.6, test_f1=0.7, locked=True)
    assert c.post("/api/registry/churn/promote", json={"job_id": "job_r"}).status_code == 409   # no model.pkl
    (store / "runs/job_r/models").mkdir()
    (store / "runs/job_r/models/model.pkl").write_bytes(b"x")
    r = c.post("/api/registry/churn/promote", json={"job_id": "job_r"})
    assert r.status_code == 409 and "locked" in r.json()["detail"]
    c.post("/api/jobs/job_r/unlock-test")
    assert c.post("/api/registry/Bad Name/promote", json={"job_id": "job_r"}).status_code == 422
    v1 = c.post("/api/registry/churn/promote", json={"job_id": "job_r", "note": "first"}).json()
    v2 = c.post("/api/registry/churn/promote", json={"job_id": "job_r"}).json()
    assert (v1["version"], v2["version"]) == (1, 2)
    reg = c.get("/api/registry").json()
    assert reg[0]["production"]["version"] == 2 and [v["status"] for v in reg[0]["versions"]] == ["production", "archived"]
    assert c.delete("/api/jobs/job_r").status_code == 409          # in use: can't be deleted
    assert c.post("/api/registry/churn/retire").status_code == 200
    assert c.post("/api/models/churn/predict-rows", json={"rows": [{"a": 1}]}).status_code == 404


def test_joins_by_uploaded_dataset_id_and_joined_columns_count(make_client, tmp_path):
    c = make_client()
    df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=60).astype(str), "sales": range(60)})
    main = upload(c, df).json()["dataset_id"]
    hol = upload(c, pd.DataFrame({"date": ["2024-01-01"], "kind": ["Holiday"]})).json()["dataset_id"]
    body = {"dataset_id": main, "merge_defaults": True, "params": {
        "base": {"task": "forecast"}, "data": {"target": "sales",
                                               "joins": [{"path": hol, "on": ["date"], "columns": [], "indicator": "is_holiday",
                                                          "known_in_advance": True}]},
        "forecast": {"time_column": "date", "covariates": ["is_holiday"], "models": ["ets"]}}}
    r = c.post("/api/params/validate", json=body)
    assert r.status_code == 200, r.text
    j = r.json()["params"]["data"]["joins"][0]
    assert j["dataset_id"] == hol and j["path"].endswith("data.csv")
    body["params"]["forecast"]["covariates"] = ["nope"]
    assert c.post("/api/params/validate", json=body).status_code == 422
    body["params"]["data"]["joins"][0]["path"] = "ds_missing"
    assert "not found" in c.post("/api/params/validate", json=body).text


def test_data_problems_caught_before_training(make_client):
    """VAL-1: settings that pass the settings check but can't work with THIS file are refused before the job
    starts, with a message that says what to change."""
    c = make_client()
    df = churn_like(200)
    df["region"] = ["north", "south", "east"] * 66 + ["north", "south"]            # 3 groups
    df["one"] = "yes"
    df["empty"] = None
    ds = upload(c, df).json()["dataset_id"]
    check = lambda **data: c.post("/api/params/validate", json={"dataset_id": ds, "params": {   # noqa: E731
        "data": {"drop_columns": [], **data}, "compare": {"fold": 5}}})
    r = check(target="churn", split="group", group_column="region")
    assert r.status_code == 422 and "3 different values" in r.text and "fold" in r.text
    r = check(target="one")
    assert r.status_code == 422 and "only one answer" in r.text
    r = check(target="empty")
    assert r.status_code == 422 and "empty" in r.text
    assert check(target="churn").status_code == 200


def test_bad_uploads_give_400_and_leave_nothing(make_client, tmp_path):
    """DATA-4: header-only (gave HTTP 500), empty, binary and one-column files: a plain 400, no folder left."""
    c = make_client()
    bad = {"header.csv": b"a,b,c\n", "empty.csv": b"", "binary.csv": bytes(range(256)) * 40,
           "one.csv": b"a\n1\n2\n"}
    for name, content in bad.items():
        r = c.post("/api/datasets", files={"file": (name, io.BytesIO(content), "text/csv")})
        assert r.status_code == 400, (name, r.status_code, r.text)
        assert "Traceback" not in r.text and "JSON compliant" not in r.text
    assert "no rows" in c.post("/api/datasets", files={"file": ("h.csv", io.BytesIO(b"a,b\n"), "text/csv")}).text
    assert list((tmp_path / "storage/datasets").iterdir()) == []


def test_unique_numbers_are_not_ids(make_client):
    """DATA-5: a whole-number measurement that happens to be unique in every row (house size on a small file) is a
    real input, not an ID. IDs are columns NAMED like one, or unique text codes."""
    c = make_client()
    n = 60
    df = pd.DataFrame({"area_sqft": range(1000, 1000 + 7 * n, 7), "customer_id": range(n),
                       "code": [f"C{i:04d}" for i in range(n)], "rooms": [1, 2, 3] * 20, "price": range(n)})
    cols = {col["name"]: col for col in upload(c, df).json()["columns"]}
    assert not cols["area_sqft"]["looks_like_id"] and not cols["price"]["looks_like_id"]
    assert cols["customer_id"]["looks_like_id"] and cols["code"]["looks_like_id"]
    assert not cols["rooms"]["looks_like_id"]


def test_health_responsive_during_upload(make_client, monkeypatch):
    """REL-2: reading a big CSV must not freeze the server; other requests keep being answered meanwhile."""
    import threading
    import app.main as m
    c = make_client()
    real = m.dataset_from_file

    def slow(*a, **kw):                         # stands in for parsing a very large file
        time.sleep(1.5)
        return real(*a, **kw)
    monkeypatch.setattr(m, "dataset_from_file", slow)
    with c:                                     # one shared event loop, as in the real server
        t = threading.Thread(target=lambda: upload(c, churn_like(50)))
        t.start()
        time.sleep(0.3)                         # the upload is now being parsed
        t0 = time.time()
        assert c.get("/api/health").status_code == 200
        waited = time.time() - t0
        t.join()
    assert waited < 0.5, f"/api/health waited {waited:.2f} s for the upload"


def test_health_responsive_during_file_prediction(make_client, monkeypatch, tmp_path):
    """REL-2: predicting a file runs predict.py (it loads the model: seconds); other requests are answered meanwhile."""
    import subprocess
    import threading
    import app.main as m
    c = make_client()
    fake_run(tmp_path / "storage", "job_p", "ds_1", cv=0.6, test_f1=0.6, locked=False)
    (tmp_path / "storage/runs/job_p/models").mkdir()
    (tmp_path / "storage/runs/job_p/models/model.pkl").write_bytes(b"")

    def slow_predict(cmd, **kw):                # stands in for predict.py loading a model
        time.sleep(1.5)
        Path(cmd[cmd.index("--output") + 1]).write_text("prediction_label\nyes\n")
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(m.subprocess, "run", slow_predict)
    with c:
        answer = {}
        t = threading.Thread(target=lambda: answer.setdefault(
            "r", c.post("/api/jobs/job_p/predict", files={"file": ("x.csv", b"a\n1\n")})))
        t.start()
        time.sleep(0.3)
        t0 = time.time()
        assert c.get("/api/health").status_code == 200
        waited = time.time() - t0
        t.join()
    assert answer["r"].status_code == 200 and answer["r"].json()["rows"] == 1, answer["r"].text
    assert waited < 0.5, f"/api/health waited {waited:.2f} s for the prediction"


def test_sample_datasets_load_with_their_settings(make_client):
    c = make_client()
    samples = {s["key"]: s for s in c.get("/api/samples").json()}
    assert {"churn", "house", "sales"} <= set(samples)
    for key in ("churn", "house"):
        meta = c.post(f"/api/samples/{key}").json()
        assert meta["sample"]["target"] in [col["name"] for col in meta["columns"]]
        assert c.get(f"/api/datasets/{meta['dataset_id']}").status_code == 200        # a normal dataset now
    assert c.post("/api/samples/nope").status_code == 404
    if samples["sales"]["available"]:
        s = c.post("/api/samples/sales").json()["sample"]
        assert s["task"] == "forecast" and s["settings"]["forecast.time_column"] == "date"


def test_sample_files_are_small_and_valid_for_their_task():
    from app.main import SAMPLES, SAMPLES_DIR
    total = 0
    for s in SAMPLES.values():
        df = pd.read_csv(SAMPLES_DIR / s["file"])
        total += (SAMPLES_DIR / s["file"]).stat().st_size
        assert s["target"] in df.columns and len(df) >= 500
        for key, value in s["settings"].items():
            cols = value if isinstance(value, list) else [value]
            if key.endswith(("time_column", "id_column", "covariates")):
                assert set(cols) <= set(df.columns), key
    assert total < 1_000_000                                                           # ships in the repo and image


def test_viewers_cannot_load_samples(make_client, tmp_path):
    from app.users import Users
    tok = Users(tmp_path / "storage/users.json").add("vic", "viewer")
    c = make_client()
    assert c.post("/api/samples/churn", headers={"X-API-Key": tok}).status_code == 403
