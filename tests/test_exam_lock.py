"""EXAM-1: while a run's exam is locked, nothing computed from the test rows is visible anywhere."""
import io
import json
import zipfile

import pytest

# distinctive numbers that only the exam could have produced
SECRET = {"accuracy": 0.8101, "f1": 0.7424, "auc": 0.8252}
SECRET_TEXT = ["0.8101", "0.7424", "0.8252", "0.6131", "0.9137", "0.4242", "0.3737", "0.5151",
               "TEST SCORES", "FAIRNESS", "classification report", "0.7171"]


def locked_run(store, jid="job_locked", forecast=False):
    """A finished run as evaluate leaves it, with every test-derived value in its files."""
    from app.jobstore import JobStore
    run = store / "runs" / jid
    for d in ("reports/plots", "reports/exam_plots", "models", "predictions"):
        (run / d).mkdir(parents=True, exist_ok=True)
    JobStore(store / "automl.db", store / "runs").put({
        "job_id": jid, "name": jid, "status": "completed", "task": "forecast" if forecast else "classification",
        "target": "churn", "sort_metric": "F1", "created_at": "2026-12-14", "test_locked": True, "owner": None,
        "dataset_id": "ds_x"})
    (run / "params.yaml").write_text("base: {task: classification}\ndata: {target: churn}\n")
    (run / "log.txt").write_text("===== STAGE: evaluate =====\nExam details are kept with the results.\n")
    (run / "reports/exam_log.txt").write_text("classification report ... TEST SCORES: {'accuracy': 0.8101}\n"
                                              "FAIRNESS: gap\n")
    (run / "reports/metrics.json").write_text(json.dumps(SECRET))
    (run / "reports/test_predictions.csv").write_text("actual,predicted\nyes,no\n")
    (run / "reports/plots/feature.png").write_bytes(b"png-train")
    (run / "reports/exam_plots/forecast.png").write_bytes(b"png-exam")
    (run / "reports/model_comparison.csv").write_text("id,Model,F1\nlr,Logistic Regression,0.6\n")
    (run / "models/model.pkl").write_bytes(b"x")
    (run / "models/schema.json").write_text(json.dumps({"task": "classification", "target": "churn",
                                                         "features": [], "threshold": 0.4}))
    exam = {"test_ci": {"f1": [0.6131, 0.9137]}, "test_scores_at_50pct": {"f1": 0.4242},
            "fairness": [{"column": "gender", "warnings": ["FAIRNESS gap"]}], "test_drift": ["0.3737 drift"],
            "test_class_counts": {"no": 5151, "yes": 7171}, "positive_rate": 0.5151,
            "majority_baseline_accuracy": 0.7171, "baseline_mae": 0.3737, "exam_warnings": ["0.4242"]}
    (run / "reports/summary.json").write_text(json.dumps({
        "stages": {"compare": {"F1": 0.6}}, "winner": {"id": "lr", "name": "Logistic Regression"},
        "threshold_used": 0.4, "test_rows": 50, "exam_keys": sorted(exam), **exam}))
    return run


def everything_a_user_can_read(c, jid):
    """Every GET route about one run (and the lists that include it)."""
    out = []
    for url in [f"/api/jobs/{jid}", f"/api/jobs/{jid}/results", f"/api/jobs/{jid}/logs", f"/api/jobs",
                f"/api/jobs/{jid}/params", f"/api/jobs/{jid}/schema", f"/api/compare?ids={jid}",
                f"/api/jobs/{jid}/exam-log", f"/api/jobs/{jid}/plots/forecast.png",
                f"/api/jobs/{jid}/plots/feature.png", f"/api/registry"]:
        r = c.get(url)
        out.append((url, r.status_code, r.content))
    z = zipfile.ZipFile(io.BytesIO(c.get(f"/api/jobs/{jid}/bundle").content))
    out += [(f"bundle:{n}", 200, z.read(n)) for n in z.namelist()]
    return out


def test_locked_run_leaks_nothing(make_client, tmp_path):
    c = make_client()
    locked_run(tmp_path / "storage")
    for url, status, body in everything_a_user_can_read(c, "job_locked"):
        text = body.decode("utf-8", "replace")
        for s in SECRET_TEXT:
            assert s not in text, f"{url} shows exam value {s!r} while locked"
        assert b"png-exam" not in body, f"{url} serves the exam plot while locked"
    res = c.get("/api/jobs/job_locked/results").json()
    assert [p["name"] for p in res["plots"]] == ["feature"]                     # training charts stay visible
    assert c.get("/api/jobs/job_locked/exam-log").status_code == 409
    assert c.get("/api/jobs/job_locked/plots/forecast.png").status_code == 404


def test_unlock_shows_the_exam(make_client, tmp_path):
    c = make_client()
    locked_run(tmp_path / "storage")
    assert c.post("/api/jobs/job_locked/unlock-test").status_code == 200
    res = c.get("/api/jobs/job_locked/results").json()
    assert res["test_scores"] == SECRET and res["summary"]["majority_baseline_accuracy"] == 0.7171
    assert res["summary"]["baseline_mae"] == 0.3737 and res["summary"]["exam_warnings"] == ["0.4242"]
    assert sorted(p["name"] for p in res["plots"]) == ["feature", "forecast"]
    assert c.get("/api/jobs/job_locked/plots/forecast.png").content == b"png-exam"
    assert "TEST SCORES" in c.get("/api/jobs/job_locked/exam-log").text


def test_older_runs_without_exam_keys_are_still_hidden(make_client, tmp_path):
    """Runs made before exam_keys existed: the fixed list TEST_ONLY_SUMMARY_KEYS still hides everything."""
    c = make_client()
    run = locked_run(tmp_path / "storage")
    sm = json.loads((run / "reports/summary.json").read_text())
    sm.pop("exam_keys")
    (run / "reports/summary.json").write_text(json.dumps(sm))
    text = c.get("/api/jobs/job_locked/results").text
    for s in SECRET_TEXT:
        assert s not in text


@pytest.mark.slow
def test_exam_lock_sweep_real_run(make_client, tmp_path):
    """Train a real locked run through the API, then read everything a user can reach: no exam number."""
    import time


    from conftest import churn_like, upload
    c = make_client()
    df = churn_like(400)
    df["gender"] = ["f", "m"] * 200
    ds = upload(c, df).json()["dataset_id"]
    job = c.post("/api/train", json={"dataset_id": ds, "lock_test": True, "params": {
        "data": {"target": "churn", "drop_columns": ["customer_id"], "sensitive_columns": ["gender"]},
        "compare": {"models": ["lr"], "fold": 3}, "tune": {"enabled": False}, "reports": {"plots": []}}}).json()
    jid = job["job_id"]
    for _ in range(180):
        if c.get(f"/api/jobs/{jid}").json()["status"] in ("completed", "failed"):
            break
        time.sleep(1)
    assert c.get(f"/api/jobs/{jid}").json()["status"] == "completed", c.get(f"/api/jobs/{jid}/logs").text[-2000:]
    run = tmp_path / "storage/runs" / jid
    m = json.loads((run / "reports/metrics.json").read_text())
    secrets = {f"{v:.4f}".rstrip("0") for v in m.values() if v not in (0, 0.5, 1)} | {"TEST SCORES", "FAIRNESS"}
    for url, status, body in everything_a_user_can_read(c, jid):
        text = body.decode("utf-8", "replace")
        for s in secrets:
            assert s not in text, f"{url} shows exam value {s!r} while locked"
    assert "TEST SCORES" in (run / "reports/exam_log.txt").read_text()
    c.post(f"/api/jobs/{jid}/unlock-test")
    assert c.get(f"/api/jobs/{jid}/results").json()["test_scores"] == m
    assert "TEST SCORES" in c.get(f"/api/jobs/{jid}/exam-log").text

