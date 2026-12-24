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


def test_cold_cache_parallel_requests(tmp_path):
    """REL-1, the review's setup: the real model server with 4 worker processes, 200 requests at once right after
    start, three cold starts. Before the fix about 1 in 3 cold starts answered some requests with a 500."""
    import os
    import socket
    import subprocess
    import sys
    import time
    from concurrent.futures import ThreadPoolExecutor

    import httpx
    from app.jobstore import JobStore
    from app.serving import Registry
    from conftest import ROOT
    storage = tmp_path / "storage"
    run = storage / "runs/job_cold"
    churn_like(600, seed=5).to_csv(tmp_path / "c.csv", index=False)
    run_pipeline(run, tmp_path / "c.csv", {"data": {"target": "churn", "drop_columns": ["customer_id"]},
                                           "compare": {"models": ["lr"], "fold": 2}, "tune": {"enabled": False},
                                           "reports": {"plots": []}})
    JobStore(storage / "automl.db", storage / "runs").put({"job_id": "job_cold", "status": "completed",
                                                           "task": "classification", "target": "churn",
                                                           "sort_metric": "F1", "created_at": "x", "owner": None})
    Registry(storage / "automl.db", storage / "runs").promote("churn", "job_cold", "local")
    rows = churn_like(50, seed=9).drop(columns=["churn", "customer_id"]).to_dict(orient="records")
    env = {**os.environ, "AUTOML_STORAGE": str(storage), "AUTOML_CONFIG": str(tmp_path / "none.json"),
           "PYTHONWARNINGS": "ignore"}
    for attempt in range(3):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.model_server:app", "--port", str(port),
                                 "--workers", "4"], cwd=ROOT, env=env, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        try:
            for _ in range(120):
                try:
                    if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1).status_code == 200:
                        break
                except httpx.HTTPError:
                    time.sleep(0.5)
            time.sleep(2)   # all four workers up, none has loaded the model yet
            post = lambda i: httpx.post(f"http://127.0.0.1:{port}/predict/churn",   # noqa: E731
                                        json={"rows": rows[i % 50:i % 50 + 1]}, timeout=120).status_code
            with ThreadPoolExecutor(200) as pool:
                codes = list(pool.map(post, range(200)))
        finally:
            proc.terminate()
            proc.wait(20)
        assert codes.count(200) == 200, f"cold start {attempt}: {200 - codes.count(200)} errors"
    assert not (storage / "logs/model_server.log").exists()             # nothing unexpected was logged


def test_model_loads_never_overlap(tmp_path, monkeypatch):
    """REL-1 root cause: PyCaret's load_model swaps sys.stdout/sys.stderr while it checks library versions, so two
    loads at the same time in one process can fail ('Bad file descriptor'). Loads must run one at a time, and a
    model asked for by many requests at once is loaded once."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    import utils
    from app.serving import ModelCache
    for j in ("job_a", "job_b"):
        (tmp_path / j / "models").mkdir(parents=True)
        (tmp_path / j / "models/model.pkl").write_bytes(b"x")
    state = {"now": 0, "max": 0, "loads": 0}
    guard = threading.Lock()

    class FakePyCaret:
        @staticmethod
        def load_model(path, verbose=False):
            with guard:
                state["now"] += 1
                state["loads"] += 1
                state["max"] = max(state["max"], state["now"])
            time.sleep(0.05)
            with guard:
                state["now"] -= 1
            return object()
    monkeypatch.setattr(utils, "pycaret_module", lambda task: FakePyCaret)
    cache = ModelCache(tmp_path)
    with ThreadPoolExecutor(40) as pool:
        list(pool.map(lambda i: cache.get(["job_a", "job_b"][i % 2], "classification", "y"), range(200)))
    assert state["max"] == 1 and state["loads"] == 2, state
