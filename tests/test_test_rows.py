"""CLAUDE.md rule 2: nothing is chosen, fitted or filled from the test (exam) rows (EXAM-2 and the general guard)."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml

from conftest import ROOT


def ingest(tmp_path, df, **data):
    """Runs the real ingest stage on df; returns (train, test, checks)."""
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    df.to_csv(tmp_path / "in.csv", index=False)
    p = yaml.safe_load((ROOT / "params.yaml").read_text())
    p["data"].update(raw_path=str(tmp_path / "in.csv"), drop_columns=[], **data)
    (run / "params.yaml").write_text(yaml.safe_dump(p))
    res = subprocess.run([sys.executable, str(ROOT / "src/ingest.py")], cwd=run, capture_output=True, text=True,
                         env={"PIPELINE_RUN_DIR": str(run), "PATH": "/usr/bin:/bin", "PYTHONWARNINGS": "ignore"})
    assert res.returncode == 0, res.stdout + res.stderr
    out = run / "data/processed"
    return pd.read_csv(out / "train.csv"), pd.read_csv(out / "test.csv"), json.loads((out / "checks.json").read_text())


def test_free_text_decided_on_train_rows(tmp_path):
    """The 'notes' column is short in the training rows and long only in the newest (exam) rows: decided on the
    training rows it is not free text, so it stays. Over the whole file it would have been dropped."""
    rng = np.random.default_rng(0)
    n = 200
    words = ["late", "fee", "card", "call", "mail", "shop", "loan", "rate", "bank", "cash", "user", "plan"]
    short = [" ".join(rng.choice(words, 5)) for _ in range(160)]                  # ~24 characters, 5 words
    long = [" ".join(rng.choice(words, 40)) + f" {i}" for i in range(40)]         # ~200 characters
    df = pd.DataFrame({"day": pd.date_range("2024-01-01", periods=n).astype(str), "x": rng.normal(size=n),
                       "notes": short + long, "y": rng.choice(["a", "b"], n)})
    train, test, checks = ingest(tmp_path, df, target="y", split="time", time_column="day", test_size=0.2,
                                 leakage_check="off")
    assert checks["free_text"] == [] and "notes" in train.columns and "notes" in test.columns


def test_free_text_still_found_and_dropped_from_both_parts(tmp_path):
    rng = np.random.default_rng(1)
    words = ["late", "fee", "card", "call", "mail", "shop", "loan", "rate", "bank", "cash"]
    df = pd.DataFrame({"x": rng.normal(size=150), "comment": [" ".join(rng.choice(words, 12)) + f" {i}" for i in range(150)],
                       "y": rng.choice(["a", "b"], 150)})
    train, test, checks = ingest(tmp_path, df, target="y", leakage_check="off")
    assert [f["column"] for f in checks["free_text"]] == ["comment"]
    assert "comment" not in train.columns and "comment" not in test.columns
