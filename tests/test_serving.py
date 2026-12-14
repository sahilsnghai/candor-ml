"""Models in use: promote -> predict (main API and model server) -> feedback -> monitor. Trains a real model."""
import importlib
import json

import pytest
from fastapi.testclient import TestClient

from conftest import churn_like, run_pipeline

pytestmark = pytest.mark.slow


def test_promote_predict_feedback_monitor(tmp_path, monkeypatch):
    storage = tmp_path / "storage"
    run = storage / "runs/job_live"
    csv = tmp_path / "c.csv"
    churn_like(1200, seed=2).to_csv(csv, index=False)
    run_pipeline(run, csv, {"data": {"target": "churn", "drop_columns": ["customer_id"]},
                            "compare": {"models": ["lr"], "fold": 3}, "tune": {"enabled": False}, "reports": {"plots": []}})
    (run / "job.json").write_text(json.dumps({"job_id": "job_live", "status": "completed", "task": "classification",
                                              "target": "churn", "sort_metric": "F1", "created_at": "2026-01-01"}))
    monkeypatch.setenv("AUTOML_STORAGE", str(storage))
    import app.main
    import app.model_server
    main = TestClient(importlib.reload(app.main).app)
    server = TestClient(importlib.reload(app.model_server).app)

    assert main.post("/api/registry/churn/promote", json={"job_id": "job_live"}).json()["version"] == 1
    new = churn_like(80, seed=11)
    rows = new.drop(columns=["churn", "customer_id"]).to_dict(orient="records")
    a = main.post("/api/models/churn/predict-rows", json={"rows": rows[:40]}).json()
    b = server.post("/predict/churn", json={"rows": rows[40:]}).json()          # the separate model server
    assert a["version"] == b["version"] == 1 and len(a["predictions"]) == len(b["predictions"]) == 40
    preds = a["predictions"] + b["predictions"]
    assert len({p["prediction_id"] for p in preds}) == 80
    assert server.get("/health").json()["models_in_use"] == ["churn"]

    outcomes = [{"prediction_id": p["prediction_id"], "actual": y} for p, y in zip(preds, new["churn"])]
    assert main.post("/api/models/churn/feedback", json={"outcomes": outcomes}).json() == {"updated": 80, "not_found": 0}
    m = main.get("/api/models/churn/monitor").json()
    assert m["predictions"] == 80 and m["live"]["rows_with_outcome"] == 80
    assert 0.5 < m["live"]["accuracy"] <= 1 and m["daily"][0]["predictions"] == 80
    assert "exam" in m and isinstance(m["warnings"], list)


def test_reproduce_gives_identical_scores_and_mlflow_logs(tmp_path, monkeypatch):
    import time
    monkeypatch.setenv("AUTOML_STORAGE", str(tmp_path / "storage"))
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.setenv("AUTOML_MLFLOW_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    import app.main
    c = TestClient(importlib.reload(app.main).app)
    ds = c.post("/api/datasets", files={"file": ("c.csv", churn_like(500).to_csv(index=False), "text/csv")}).json()

    def wait(jid):
        for _ in range(120):
            j = c.get(f"/api/jobs/{jid}").json()
            if j["status"] not in ("queued", "running"):
                return j
            time.sleep(1)

    first = c.post("/api/train", json={"dataset_id": ds["dataset_id"], "params": {
        "data": {"target": "churn", "drop_columns": ["customer_id"]}, "compare": {"models": ["lr", "dt"], "fold": 3},
        "tune": {"enabled": False}, "reports": {"plots": []}}}).json()["job_id"]
    assert wait(first)["status"] == "completed"
    again = c.post(f"/api/jobs/{first}/reproduce").json()["job_id"]
    assert wait(again)["status"] == "completed"
    rep = c.get(f"/api/jobs/{again}/results").json()["reproduction"]
    assert rep == {"of": first, "same_data": True, "same_code": True, "same_versions": True,
                   "scores_match": True, "differences": {}}
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    runs = mlflow.search_runs(experiment_names=["automl-churn"])
    assert len(runs) == 2 and "metrics.test_f1" in runs.columns
