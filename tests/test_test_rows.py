"""CLAUDE.md rule 2: nothing is chosen, fitted or filled from the test (exam) rows (EXAM-2 and the general guard)."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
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


# ---------------------------------------------------------------- the general guard (slow: real training)
def rows_for_guard(n=500, seed=3):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    y = np.where(x1 + 0.7 * x2 + rng.normal(0, 0.8, n) > 0.3, "yes", "no")
    x3 = rng.normal(50, 10, n)
    x3[rng.random(n) < 0.15] = np.nan                       # empty cells: filled from the training rows only
    return pd.DataFrame({"day": pd.date_range("2023-01-01", periods=n).astype(str), "x1": x1.round(4),
                         "x2": x2.round(4), "x3": x3.round(2), "plan": rng.choice(["basic", "pro"], n),
                         "noise": rng.normal(size=n).round(4), "y": y,
                         "notes": [" ".join(rng.choice(WORDS, 3)) for _ in range(n)]})


WORDS = ["late", "fee", "card", "call", "mail", "shop", "loan", "rate", "bank", "cash", "user", "plan"]


def change_only_exam_rows(df, exam_share=0.2):
    """The newest 20% of days are the exam (time split). Change everything in them except the dates."""
    rng = np.random.default_rng(99)
    out, exam = df.copy(), df.index[-int(len(df) * exam_share):]
    out.loc[exam, "y"] = np.where(df.loc[exam, "y"] == "yes", "no", "yes")       # every answer flipped
    out.loc[exam, "x1"] = rng.normal(100, 50, len(exam)).round(4)               # values far outside training
    out.loc[exam, "x2"] = rng.permutation(df.loc[exam, "x2"].to_numpy())
    out.loc[exam, "x3"] = np.nan                                                 # all empty
    out.loc[exam, "plan"] = "enterprise"                                         # a category never seen
    out.loc[exam, "noise"] = (out.loc[exam, "y"] == "yes").astype(float)        # gives the answer away
    out.loc[exam, "notes"] = [" ".join(rng.choice(WORDS, 40)) + f" {i}" for i in range(len(exam))]   # free text
    return out


def model_imputers(run):
    """The fitted fill values inside the saved PyCaret pipeline (e.g. the median used for empty x3)."""
    import joblib
    pipe = joblib.load(run / "models/model.pkl")
    out = {}
    for name, step in pipe.steps:
        inner = getattr(step, "transformer", None)
        if inner is not None and hasattr(inner, "statistics_"):
            out[name] = [str(v) for v in inner.statistics_]
    return out


def choices(run):
    """Everything decided during training, from the run's files (timings left out)."""
    rd = lambda p: json.loads((run / p).read_text())   # noqa: E731
    s, checks, schema = rd("reports/summary.json"), rd("data/processed/checks.json"), rd("models/schema.json")
    board = pd.read_csv(run / "reports/model_comparison.csv").drop(columns=["TT (Sec)"], errors="ignore")
    cv = {stage: {k: v for k, v in scores.items() if k != "TT (Sec)"} for stage, scores in s["stages"].items()}
    return {"winner": s["winner"], "final_model": s["final_model"], "threshold": s.get("threshold"),
            "cv_scores": cv, "skill": s.get("skill"), "tuning": s.get("tuning"),
            "leaderboard": board.round(6).to_dict("records"),
            "dropped": checks["dropped_columns"], "suspicious": checks["suspicious_columns"],
            "leak_scores": checks["leakage"], "free_text": checks["free_text"],
            "training_stats": schema["features"], "fill_values": model_imputers(run)}


@pytest.mark.slow
def test_changing_only_exam_rows_changes_no_choice(tmp_path):
    """CLAUDE.md rule 2, end to end: train twice, the second time with every exam row changed (answers flipped,
    values out of range, all empty, a new category, a column that gives the answer away only in the exam,
    a short text column that becomes free text only in the exam).
    The chosen model, cut-off, dropped columns, fill values and CV scores must be identical; only the exam
    score may change."""
    from conftest import run_pipeline
    over = {"data": {"target": "y", "split": "time", "time_column": "day", "test_size": 0.2,
                     "leakage_check": "drop", "drop_columns": []},
            "preprocess": {"numeric_imputation": "median"},
            "compare": {"models": ["lr", "dt", "rf"], "fold": 3},
            "tune": {"enabled": True, "n_iter": 3}, "reports": {"plots": []}}
    runs = {}
    for name, df in (("original", rows_for_guard()), ("exam_changed", change_only_exam_rows(rows_for_guard()))):
        df.to_csv(tmp_path / f"{name}.csv", index=False)
        runs[name] = run_pipeline(tmp_path / name, tmp_path / f"{name}.csv", over)
    a, b = choices(tmp_path / "original"), choices(tmp_path / "exam_changed")
    for key in a:
        assert a[key] == b[key], f"'{key}' changed when only the exam rows changed:\n{a[key]}\n{b[key]}"
    assert a["fill_values"], "no fill values found in the saved model"
    assert runs["original"]["metrics"] != runs["exam_changed"]["metrics"]   # the exam itself did change


# ---------------------------------------------------------------- ML-8: ID columns are not model inputs
def with_ids(n=200, seed=5):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"customer_id": [f"C{i:05d}" for i in range(n)],            # named like an ID
                         "code": [f"X{rng.integers(1e9)}-{i}" for i in range(n)],     # text, different in every row
                         "user_email": [f"u{i % 150}@x.org" for i in range(n)],       # named like an ID, repeats
                         "area": rng.uniform(40, 200, n).round(3),                    # unique numbers: a measurement
                         "plan": rng.choice(["basic", "pro"], n),
                         "y": rng.choice(["yes", "no"], n)})


def test_id_columns_are_left_out_on_every_route(tmp_path):
    """ML-8: an ID (customer_id) lets a model memorise training rows: on the sample churn data it took the exam
    AUC from 0.80 to 0.56. The UI pre-ignored IDs; the pipeline now leaves them out itself (CLI and API alike),
    with the same rule as the UI, decided on the training rows."""
    train, test, checks = ingest(tmp_path, with_ids(), target="y", leakage_check="off")
    assert checks["id_columns"] == ["customer_id", "code", "user_email"]
    assert not {"customer_id", "code", "user_email"} & (set(train.columns) | set(test.columns))
    assert "area" in train.columns and "plan" in train.columns
    train, _, checks = ingest(tmp_path, with_ids(), target="y", leakage_check="off", drop_ids=False)
    assert checks["id_columns"] == [] and "customer_id" in train.columns


def test_drop_ids_is_validated():
    from utils import config_errors
    p = yaml.safe_load((ROOT / "params.yaml").read_text())
    p["data"]["drop_ids"] = "sometimes"
    assert any("data.drop_ids" in e for e in config_errors(p))
