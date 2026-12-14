"""
Score floors on the three public Kaggle datasets this project was tested with.
If a change makes any score drop below its floor, something got worse.

The CSVs are not in the repo. Put them in one folder and run:
    AUTOML_BENCH_DIR=/path/to/folder uv run pytest -m bench
  titanic.csv     https://www.kaggle.com/c/titanic          (train.csv)
  telco.csv       https://www.kaggle.com/datasets/blastchar/telco-customer-churn
  creditcard.csv  https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
"""
import os
from pathlib import Path

import pytest

from conftest import run_pipeline

BENCH = Path(os.environ.get("AUTOML_BENCH_DIR", "/nonexistent"))
pytestmark = [pytest.mark.slow, pytest.mark.bench]

CASES = {
    "titanic": ({"data": {"target": "Survived", "drop_columns": ["PassengerId", "Name", "Ticket", "Cabin"]},
                 "compare": {"models": ["lr", "rf"], "fold": 5}},
                {"auc": 0.82, "f1": 0.68}),
    "telco": ({"data": {"target": "Churn", "drop_columns": ["customerID", "TotalCharges"]},
               "compare": {"models": ["lr", "rf"], "fold": 5}},
              {"auc": 0.80, "f1": 0.55}),
    # rare class (0.17%): the optimized cut-off is what makes F1 usable here
    "creditcard": ({"data": {"target": "Class", "drop_columns": ["Time"]},
                    "compare": {"models": ["lr"], "fold": 3}},
                   {"auc": 0.95, "f1": 0.60}),
}


@pytest.mark.parametrize("name", CASES)
def test_benchmark(name, tmp_path):
    csv = BENCH / f"{name}.csv"
    if not csv.exists():
        pytest.skip(f"{csv} not found (set AUTOML_BENCH_DIR)")
    overrides, floors = CASES[name]
    overrides = {**overrides, "tune": {"enabled": False}, "reports": {"plots": []}}
    out = run_pipeline(tmp_path / name, csv, overrides)
    m = out["metrics"]
    print(name, m, "cut-off", out["summary"].get("threshold_used"))
    if os.environ.get("AUTOML_BENCH_OUT"):   # collect the numbers (old vs new in the CHANGELOG)
        import json
        with open(os.environ["AUTOML_BENCH_OUT"], "a") as f:
            f.write(json.dumps({"name": name, **m, "cutoff": out["summary"].get("threshold_used")}) + "\n")
    for k, floor in floors.items():
        assert m[k] >= floor, f"{name}: {k} {m[k]} fell below {floor}"
    assert out["summary"]["data_checks"]["suspicious_columns"] == []
