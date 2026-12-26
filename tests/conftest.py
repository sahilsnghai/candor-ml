import importlib
import io
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("PYCARET_CUSTOM_LOGGING_PATH", os.devnull)   # no logs.log in the repo
# tests never read a developer's own configuration.json (CFG-1)
os.environ["AUTOML_CONFIG"] = str(ROOT / "tests" / "no-configuration.json")


def churn_like(n=600, seed=0, leak=False) -> pd.DataFrame:
    """Small binary dataset with a real (but imperfect) signal, ~25% positives."""
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, n)
    monthly = rng.normal(70, 20, n).round(2)
    contract = rng.choice(["month", "year", "two_year"], n, p=[0.5, 0.3, 0.2])
    logit = -0.04 * tenure + 0.02 * (monthly - 70) + np.where(contract == "month", 1.2, -0.8)
    churn = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df = pd.DataFrame({"customer_id": np.arange(n), "tenure": tenure, "monthly": monthly,
                       "contract": contract, "churn": np.where(churn == 1, "yes", "no")})
    if leak:
        df["refund_amount"] = churn * rng.uniform(10, 100, n).round(2)
    return df


@pytest.fixture
def churn_df():
    return churn_like()


def run_pipeline(run_dir: Path, csv: Path, overrides: dict, env: dict = None) -> dict:
    """Runs ingest -> train -> evaluate exactly like the API does, in its own folder. env: extra variables."""
    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    for section, values in overrides.items():
        params.setdefault(section, {}).update(values)
    params["data"]["raw_path"] = str(csv)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "params.yaml").write_text(yaml.safe_dump(params))
    env = {"PIPELINE_RUN_DIR": str(run_dir), "PYTHONWARNINGS": "ignore", "PATH": "/usr/bin:/bin", **(env or {})}
    for stage in ("ingest", "train", "evaluate"):
        res = subprocess.run([sys.executable, str(ROOT / "src" / f"{stage}.py")], cwd=run_dir, env=env,
                             capture_output=True, text=True)
        assert res.returncode == 0, f"{stage} failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}"
    import json
    return {"metrics": json.loads((run_dir / "reports/metrics.json").read_text()),
            "summary": json.loads((run_dir / "reports/summary.json").read_text()),
            "schema": json.loads((run_dir / "models/schema.json").read_text())}


@pytest.fixture
def make_client(tmp_path, monkeypatch):
    """A test client of a fresh server (app.main is reloaded) with its own storage folder.
    env: AUTOML_<KEY>=value settings for this server."""
    from fastapi.testclient import TestClient

    def make(**env):
        for k in [k for k in os.environ if k.startswith("AUTOML_")]:
            monkeypatch.delenv(k, raising=False)
        monkeypatch.setenv("AUTOML_CONFIG", str(tmp_path / "no-configuration.json"))   # ignore a local file
        monkeypatch.setenv("AUTOML_STORAGE", str(tmp_path / "storage"))
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        import app.main
        return TestClient(importlib.reload(app.main).app)
    return make


def upload(client, df, name="d.csv", **kw):
    return client.post("/api/datasets", files={"file": (name, io.BytesIO(df.to_csv(index=False).encode()), "text/csv")},
                       **kw)
