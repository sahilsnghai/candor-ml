"""Job store (app/jobstore.py): shared queue, limits, restart recovery."""
import json
import os
import subprocess
import sys
import time

import pytest
import yaml

from app.jobstore import HOST, JobStore, worker_alive
from conftest import ROOT, churn_like

DEAD = f"{HOST}:999999"   # a pid that doesn't exist on this machine


def job(i, **kw):
    return {"job_id": f"job_{i}", "status": "queued", "created_at": f"2026-01-0{i}", **kw}


def store(tmp_path):
    (tmp_path / "runs").mkdir(exist_ok=True)
    return JobStore(tmp_path / "db.sqlite", tmp_path / "runs")


def test_claim_respects_global_limit_and_order(tmp_path):
    s = store(tmp_path)
    for i in (2, 1, 3):
        s.put(job(i))
    a = s.claim("w1", max_running=2)
    b = s.claim("w2", max_running=2)                # another worker / server process
    assert (a["job_id"], b["job_id"]) == ("job_1", "job_2") and a["attempts"] == 1
    assert s.claim("w3", max_running=2) is None     # limit is for all workers together
    s.update("job_1", status="completed")
    assert s.claim("w3", max_running=2)["job_id"] == "job_3"


def test_dead_worker_job_is_requeued_then_failed_after_max_attempts(tmp_path):
    assert worker_alive(f"{HOST}:{os.getpid()}") and not worker_alive(DEAD)
    s = store(tmp_path)
    s.put(job(1, status="running", worker=DEAD, heartbeat=time.time(), attempts=1, stages_done=["ingest"]))
    assert s.requeue_stale() == ["job_1"]
    j = s.get("job_1")
    assert j["status"] == "queued" and j["resumed"] and "after ingest" in j["message"]
    s.update("job_1", status="running", worker=DEAD, attempts=3)
    s.requeue_stale()
    assert s.get("job_1")["status"] == "failed"


def test_live_worker_with_fresh_heartbeat_is_left_alone(tmp_path):
    s = store(tmp_path)
    me = f"{HOST}:{os.getpid()}"
    s.put(job(1, status="running", worker=me, heartbeat=time.time()))
    assert s.requeue_stale() == [] and s.beat("job_1", me) == "running"


def test_old_job_json_is_imported_and_deleted_runs_forgotten(tmp_path):
    s = store(tmp_path)
    (tmp_path / "runs/job_9").mkdir()
    (tmp_path / "runs/job_9/job.json").write_text(json.dumps(job(9, status="completed")))
    assert s.get("job_9")["status"] == "completed"
    (tmp_path / "runs/job_9/job.json").unlink()
    (tmp_path / "runs/job_9").rmdir()
    assert all(j["job_id"] != "job_9" for j in s.all())


@pytest.mark.slow
def test_interrupted_job_resumes_from_unfinished_stage(tmp_path, monkeypatch):
    """A job whose server died after ingest is picked up by a new server and finishes without redoing ingest."""
    storage = tmp_path / "storage"
    run = storage / "runs" / "job_resume"
    run.mkdir(parents=True)
    csv = tmp_path / "c.csv"
    churn_like(400).to_csv(csv, index=False)
    p = yaml.safe_load((ROOT / "params.yaml").read_text())
    p["data"].update(raw_path=str(csv), target="churn", drop_columns=["customer_id"])
    p["compare"].update(models=["lr"], fold=2)
    p["tune"]["enabled"] = False
    p["reports"]["plots"] = []
    (run / "params.yaml").write_text(yaml.safe_dump(p))
    env = {**os.environ, "PIPELINE_RUN_DIR": str(run)}
    subprocess.run([sys.executable, str(ROOT / "src/ingest.py")], env=env, cwd=run, check=True, capture_output=True)
    JobStore(storage / "automl.db", storage / "runs").put({
        "job_id": "job_resume", "name": "x", "status": "running", "worker": DEAD, "heartbeat": time.time(),
        "stage": "train", "stages_done": ["ingest"], "attempts": 1, "task": "classification", "target": "churn",
        "sort_metric": "F1", "created_at": "2026-01-01", "dataset_id": None})
    monkeypatch.setenv("AUTOML_STORAGE", str(storage))
    import importlib

    import app.main
    m = importlib.reload(app.main)
    for _ in range(120):
        if m.jobs.get("job_resume")["status"] in ("completed", "failed"):
            break
        time.sleep(1)
    j = m.jobs.get("job_resume")
    assert j["status"] == "completed", j.get("error")
    assert j["stages_done"] == ["ingest", "train", "evaluate"] and j["attempts"] == 2
    log = (run / "log.txt").read_text()
    assert "RESUMED" in log and "STAGE: ingest" not in log


@pytest.mark.slow
def test_stage_survives_server_restart_and_is_adopted(tmp_path):
    """Kill the server in the middle of training (like uvicorn --reload does) and start a new one:
    the training keeps running and is followed again; it is NOT started over."""
    import signal
    import socket as sk
    import httpx

    def start(port):
        env = {**os.environ, "AUTOML_STORAGE": str(tmp_path / "storage"), "PYTHONWARNINGS": "ignore"}
        p = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(port)], cwd=ROOT,
                             env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        for _ in range(60):
            try:
                return p, httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30) if httpx.get(f"http://127.0.0.1:{port}/api/health").status_code == 200 else None
            except httpx.HTTPError:
                time.sleep(0.5)
        raise RuntimeError("server did not start")

    with sk.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server, c = start(port)
    ds = c.post("/api/datasets", files={"file": ("c.csv", churn_like(3000).to_csv(index=False), "text/csv")}).json()
    job = c.post("/api/train", json={"dataset_id": ds["dataset_id"], "params": {
        "data": {"target": "churn", "drop_columns": ["customer_id"]},
        "compare": {"models": ["lr", "rf", "et", "lightgbm"], "fold": 5},
        "tune": {"enabled": True, "n_iter": 10}, "reports": {"plots": []}}}).json()["job_id"]
    for _ in range(120):
        if c.get(f"/api/jobs/{job}").json()["stage"] == "train":
            break
        time.sleep(0.5)
    time.sleep(3)
    os.killpg(server.pid, signal.SIGKILL)          # the server dies; the training process must not
    server.wait()
    server, c = start(port)
    try:
        for _ in range(240):
            j = c.get(f"/api/jobs/{job}").json()
            if j["status"] in ("completed", "failed"):
                break
            time.sleep(1)
        assert j["status"] == "completed", j.get("error")
        log = c.get(f"/api/jobs/{job}/logs").text
        assert "kept running and is followed again" in log
        assert log.count("STAGE: train") == 1              # training was not started over
        assert "@@PROGRESS" not in log and j["attempts"] == 1
    finally:
        os.killpg(server.pid, signal.SIGTERM)
