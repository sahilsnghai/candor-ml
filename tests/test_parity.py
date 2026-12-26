"""CLI and API give identical results (CLAUDE.md rule 5): the same file and settings, trained once with the stage
scripts as `dvc repro` runs them and once through POST /api/train, must give the same settings, choices and scores.
Slow (real training)."""
import json
import time

import numpy as np
import pandas as pd
import pytest
import yaml

from conftest import churn_like, run_pipeline, upload

pytestmark = pytest.mark.slow

DIFFERENT_BY_DESIGN = {"raw_path", "train_seconds", "seconds", "TT (Sec)", "created_at", "path"}


def strip(v):
    """Leaves out run times and file locations (the API run lives in storage/, the CLI run elsewhere)."""
    if isinstance(v, dict):
        return {k: strip(x) for k, x in v.items() if k not in DIFFERENT_BY_DESIGN and not k.endswith("_seconds")}
    if isinstance(v, list):
        return [strip(x) for x in v]
    return round(v, 6) if isinstance(v, float) else v


def outputs(run):
    rd = lambda p: json.loads((run / p).read_text())   # noqa: E731
    board = pd.read_csv(run / "reports/model_comparison.csv").drop(columns=["TT (Sec)"], errors="ignore")
    return {"params": strip(yaml.safe_load((run / "params.yaml").read_text())),
            "metrics": strip(rd("reports/metrics.json")), "summary": strip(rd("reports/summary.json")),
            "checks": strip(rd("data/processed/checks.json")), "schema": strip(rd("models/schema.json")),
            "leaderboard": board.round(6).to_dict("records")}


def api_run(c, df, params):
    ds = upload(c, df).json()["dataset_id"]
    jid = c.post("/api/train", json={"dataset_id": ds, "params": params}).json()["job_id"]
    for _ in range(300):
        if c.get(f"/api/jobs/{jid}").json()["status"] in ("completed", "failed"):
            break
        time.sleep(1)
    assert c.get(f"/api/jobs/{jid}").json()["status"] == "completed", c.get(f"/api/jobs/{jid}/logs").text[-2000:]
    return jid


def houses(n=300, seed=4):
    rng = np.random.default_rng(seed)
    area, rooms = rng.uniform(40, 200, n), rng.integers(1, 6, n)
    return pd.DataFrame({"area": area.round(1), "rooms": rooms, "city": rng.choice(["a", "b", "c"], n),
                         "price": (area * 3000 + rooms * 10000 + rng.normal(0, 20000, n)).round(0)})


CASES = {
    "classification": (lambda: churn_like(400), {
        "base": {"task": "classification"},
        "data": {"target": "churn", "drop_columns": ["customer_id"]},
        "compare": {"models": ["lr", "dt"], "fold": 3}, "tune": {"enabled": True, "n_iter": 3},
        "reports": {"plots": []}}),
    "regression": (houses, {
        "base": {"task": "regression"},
        "data": {"target": "price", "drop_columns": []},
        "compare": {"models": ["lr", "ridge", "dt"], "fold": 3, "sort_metric": "MAE"}, "tune": {"enabled": False},
        "reports": {"plots": []}}),
}


@pytest.mark.parametrize("task", list(CASES))
def test_cli_and_api_give_identical_results(task, make_client, tmp_path):
    make_df, params = CASES[task]
    df = make_df()
    df.to_csv(tmp_path / "data.csv", index=False)
    run_pipeline(tmp_path / "cli", tmp_path / "data.csv", params)
    c = make_client()
    jid = api_run(c, df, params)
    cli, api = outputs(tmp_path / "cli"), outputs(tmp_path / "storage/runs" / jid)
    for key in cli:
        assert cli[key] == api[key], f"{task}: '{key}' differs between the CLI and the API"
    assert cli["metrics"], "no scores were written"
