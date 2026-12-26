"""
End-to-end: the real ingest -> train -> evaluate scripts on small synthetic data.
Slow (PyCaret training), so marked `slow`:   uv run pytest -m slow
Each test checks numbers that must hold after any change, not just "it ran".
"""
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT, churn_like, run_pipeline

pytestmark = pytest.mark.slow
QUICK = {"compare": {"models": ["lr", "dt"], "fold": 3}, "tune": {"enabled": False}, "reports": {"plots": []}}


def test_binary_with_threshold_and_ci(tmp_path):
    csv = tmp_path / "churn.csv"
    churn_like(1500, seed=3).to_csv(csv, index=False)
    out = run_pipeline(tmp_path / "run", csv, {"data": {"target": "churn", "drop_columns": ["customer_id"]}, **QUICK})
    m, s = out["metrics"], out["summary"]
    assert m["auc"] > 0.7 and m["f1"] > 0.4
    assert out["schema"]["positive_label"] == "yes"
    assert [f["name"] for f in out["schema"]["features"]] == ["tenure", "monthly", "contract"]
    assert 0 < s["threshold_used"] < 1 and s["threshold"]["rows_used"] == 1200
    for k, (lo, hi) in s["test_ci"].items():
        assert lo <= m[k] <= hi
    assert s["data_checks"]["suspicious_columns"] == []


def test_leak_is_dropped_and_predict_checks_columns(tmp_path):
    csv = tmp_path / "leaky.csv"
    churn_like(800, leak=True).to_csv(csv, index=False)
    run = tmp_path / "run"
    out = run_pipeline(run, csv, {"data": {"target": "churn", "drop_columns": ["customer_id"],
                                           "leakage_check": "drop"}, **QUICK})
    assert out["summary"]["data_checks"]["dropped_columns"] == ["refund_amount"]
    assert "refund_amount" not in [f["name"] for f in out["schema"]["features"]]
    assert out["metrics"]["auc"] < 0.95        # no longer "too good to be true"

    new = churn_like(20, seed=9).drop(columns=["churn"])
    env = {"PIPELINE_RUN_DIR": str(run), "PYTHONWARNINGS": "ignore", "PATH": "/usr/bin:/bin"}
    predict = [sys.executable, str(ROOT / "src/predict.py"), "--output", str(run / "p.csv"), "--input"]
    new.drop(columns=["tenure"]).to_csv(run / "missing.csv", index=False)
    r = subprocess.run(predict + [str(run / "missing.csv")], cwd=run, env=env, capture_output=True, text=True)
    assert r.returncode == 2 and "tenure" in r.stderr
    new.to_csv(run / "ok.csv", index=False)
    r = subprocess.run(predict + [str(run / "ok.csv")], cwd=run, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert len(pd.read_csv(run / "p.csv")) == 20


def test_group_split_keeps_group_out_of_features(tmp_path):
    df = churn_like(900)
    df["customer"] = df.index // 3
    csv = tmp_path / "g.csv"
    df.to_csv(csv, index=False)
    # with a chart, so PyCaret's own hold-out (picked by group, ML-8) is used
    out = run_pipeline(tmp_path / "run", csv, {"data": {"target": "churn", "drop_columns": ["customer_id"],
                                                        "split": "group", "group_column": "customer"},
                                               **QUICK, "reports": {"plots": ["confusion_matrix"]}})
    train = pd.read_csv(tmp_path / "run/data/processed/train.csv")
    test = pd.read_csv(tmp_path / "run/data/processed/test.csv")
    assert set(train.customer).isdisjoint(test.customer)
    assert "customer" not in [f["name"] for f in out["schema"]["features"]]
    assert (tmp_path / "run/reports/plots/Confusion Matrix.png").exists()
    assert out["summary"]["test_ci_method"] == "whole groups of 'customer'"        # ML-4


def test_time_split_regression(tmp_path):
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({"day": pd.date_range("2023-01-01", periods=n).astype(str),
                       "size": rng.uniform(50, 200, n), "rooms": rng.integers(1, 6, n)})
    df["price"] = 3 * df["size"] + 20 * df.rooms + rng.normal(0, 10, n)
    csv = tmp_path / "h.csv"
    df.sample(frac=1, random_state=0).to_csv(csv, index=False)
    out = run_pipeline(tmp_path / "run", csv, {
        "base": {"task": "regression"},
        "data": {"target": "price", "drop_columns": [], "stratify": False, "split": "time", "time_column": "day"},
        "compare": {"models": ["lr", "dt"], "fold": 3, "sort_metric": "MAE"},
        "tune": {"enabled": False}, "reports": {"plots": []}})
    assert out["metrics"]["r2"] > 0.9
    assert out["schema"]["threshold"] is None
    test = pd.read_csv(tmp_path / "run/data/processed/test.csv")
    assert len(test) == 120 and test.day.min() == "2024-04-25"   # newest 20% of the 600 days


def test_tune_top_n_and_time_limit(tmp_path):
    csv = tmp_path / "churn.csv"
    churn_like(900, seed=4).to_csv(csv, index=False)
    out = run_pipeline(tmp_path / "run", csv, {
        "data": {"target": "churn", "drop_columns": ["customer_id"]},
        "compare": {"models": ["lr", "dt", "ridge"], "fold": 3},
        "tune": {"enabled": True, "n_iter": 4, "top_n": 2, "time_limit": 5}, "reports": {"plots": []}})
    s = out["summary"]
    assert len(s["tuning"]) == 2 and all(t["tries"] <= 4 for t in s["tuning"] if "tries" in t)
    tuned_ids = {t["id"] for t in s["tuning"]}
    assert s["winner"]["id"] in tuned_ids
    # the kept score of the winner is at least its score before tuning
    win = next(t for t in s["tuning"] if t["id"] == s["winner"]["id"])
    assert s["stages"]["tune"]["F1"] >= win["before"] - 1e-9


def test_free_text_drop_and_use_and_drift_on_predict(tmp_path):
    rng = np.random.default_rng(0)
    df = churn_like(800, seed=5)
    unhappy = ["the internet keeps dropping every evening and nobody from support calls back",
               "billing charged me twice this month and I want to cancel the whole contract"]
    happy = ["very happy with the speed and the price, the new plan works well for my family",
             "support fixed my router problem quickly and the monthly bill is clear and fair"]
    df["feedback"] = [f"{rng.choice(unhappy if c == 'yes' and rng.random() < 0.7 else happy)} #{i}"
                      for i, c in enumerate(df.churn)]
    csv = tmp_path / "fb.csv"
    df.to_csv(csv, index=False)
    base = {"target": "churn", "drop_columns": ["customer_id"]}

    dropped = run_pipeline(tmp_path / "drop", csv, {"data": base, **QUICK})
    assert dropped["summary"]["data_checks"]["free_text"][0]["column"] == "feedback"
    assert "feedback" not in [f["name"] for f in dropped["schema"]["features"]]

    used = run_pipeline(tmp_path / "use", csv, {"data": {**base, "free_text": "use"}, **QUICK})
    assert used["summary"]["data_checks"]["text_features"] == ["feedback"]
    assert any("text" in s.lower() or "tfidf" in s.lower() for s in used["summary"]["preprocessing_steps"])
    assert used["metrics"]["auc"] > dropped["metrics"]["auc"]     # the words carry real signal here

    # drift: prices in another unit -> the prediction still works, with a warning
    run = tmp_path / "drop"
    new = churn_like(50, seed=9).drop(columns=["churn"])
    new["feedback"] = "fine"
    new["monthly"] = new["monthly"] * 80
    new.to_csv(run / "new.csv", index=False)
    env = {"PIPELINE_RUN_DIR": str(run), "PYTHONWARNINGS": "ignore", "PATH": "/usr/bin:/bin"}
    r = subprocess.run([sys.executable, str(ROOT / "src/predict.py"), "--input", str(run / "new.csv"),
                        "--output", str(run / "p.csv")], cwd=run, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "note: 'monthly'" in r.stdout and "outside the range seen in training" in r.stdout


def test_fairness_report_and_reasons(tmp_path):
    rng = np.random.default_rng(1)
    df = churn_like(1500, seed=6)
    df["gender"] = rng.choice(["f", "m"], len(df))
    csv = tmp_path / "f.csv"
    df.to_csv(csv, index=False)
    run = tmp_path / "run"
    # gender is NOT a model input (ignored) but still reported on
    out = run_pipeline(run, csv, {"data": {"target": "churn", "drop_columns": ["customer_id", "gender"],
                                           "sensitive_columns": ["gender", "tenure"]}, **QUICK})
    assert "gender" not in [f["name"] for f in out["schema"]["features"]]
    fair = {f["column"]: f for f in out["summary"]["fairness"]}
    assert {g["group"] for g in fair["gender"]["groups"]} == {"f", "m"}
    assert sum(g["rows"] for g in fair["gender"]["groups"]) == out["summary"]["test_rows"]
    assert len(fair["tenure"]["groups"]) == 4                      # number -> 4 bands
    assert all("selection_rate" in g for g in fair["gender"]["groups"])

    new = churn_like(5, seed=9).drop(columns=["churn"])
    new.to_csv(run / "new.csv", index=False)
    env = {"PIPELINE_RUN_DIR": str(run), "PYTHONWARNINGS": "ignore", "PATH": "/usr/bin:/bin"}
    r = subprocess.run([sys.executable, str(ROOT / "src/predict.py"), "--input", str(run / "new.csv"),
                        "--output", str(run / "p.csv"), "--explain"], cwd=run, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    p = pd.read_csv(run / "p.csv")
    assert p["reason_1"].notna().all() and p["reason_1"].str.contains(r"\(\+|\(-").all()
    # the strongest reasons are real signals (tenure, contract, monthly), never the ignored id
    assert not p[["reason_1", "reason_2", "reason_3"]].stack().str.startswith("customer_id").any()


def test_shap_reasons_for_tree_model_and_fallback(tmp_path):
    pytest.importorskip("shap")
    import os
    csv = tmp_path / "c.csv"
    churn_like(900, seed=8).to_csv(csv, index=False)
    run = tmp_path / "run"
    run_pipeline(run, csv, {"data": {"target": "churn", "drop_columns": ["customer_id"]},
                            "compare": {"models": ["rf"], "fold": 3}, "tune": {"enabled": False},
                            "reports": {"plots": []}, "threshold": {"optimize": False}})
    os.environ["PIPELINE_RUN_DIR"] = str(run)
    from utils import load_schema, predict_frame, pycaret_module
    pc = pycaret_module("classification")
    model = pc.load_model(str(run / "models/model"), verbose=False)
    X = churn_like(30, seed=3).drop(columns=["churn", "customer_id"])
    sh, _ = predict_frame(pc, model, X, load_schema(run), explain=30, run_root=run, explain_method="shap")
    sw, _ = predict_frame(pc, model, X, load_schema(run), explain=30, run_root=run, explain_method="swap")
    assert sh.attrs["reason_method"] == "shap" and sw.attrs["reason_method"] == "swap"
    # SHAP sums the one-hot parts of 'contract' back into one column, like the swap method
    cols = {r["column"] for rows in sh.attrs["reasons"] for r in rows}
    assert cols <= {"tenure", "monthly", "contract"}
    agree = sum(a[0]["column"] == b[0]["column"] for a, b in zip(sh.attrs["reasons"], sw.attrs["reasons"]))
    assert agree >= 18      # the two methods mostly agree on the strongest reason


def test_no_skill_model_is_flagged_and_keeps_half(tmp_path):
    """ML-1: the target is pure noise. The run must say so loudly and keep the 50% cut-off, instead of moving it
    so that the model says 'yes' to everyone and looks fine."""
    df = churn_like(800, seed=3)
    df["churn"] = np.random.default_rng(7).choice(["yes", "no"], len(df), p=[0.35, 0.65])
    csv = tmp_path / "noise.csv"
    df.to_csv(csv, index=False)
    out = run_pipeline(tmp_path / "run", csv, {"data": {"target": "churn", "drop_columns": ["customer_id"]},
                                               "compare": {"models": ["lr", "dt"], "fold": 3},
                                               "tune": {"enabled": False}, "reports": {"plots": []}})
    s = out["summary"]
    assert s["skill"]["beats_dummy"] is False and s["skill"]["dummy"]["AUC"] == 0.5
    assert any("guess" in w for w in s["skill_warnings"])
    assert out["schema"]["threshold"] == 0.5 and "does not beat" in s["threshold"]["source"]
    board = pd.read_csv(tmp_path / "run/reports/model_comparison.csv")
    assert "dummy" not in set(board["id"])                     # scored, but not in the race unless chosen
    assert "exam_warnings" in s["exam_keys"]


def test_multiclass_macro_f1_run(tmp_path):
    """ML-2: three answers, one rare; Macro F1 picks the winner and is reported next to the weighted F1."""
    rng = np.random.default_rng(5)
    n = 900
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    plan = np.where(x1 > 1.7, "enterprise", np.where(x2 > 0, "pro", "basic"))   # enterprise ~4%
    df = pd.DataFrame({"x1": x1, "x2": x2, "noise": rng.normal(size=n), "plan": plan})
    df.to_csv(tmp_path / "plans.csv", index=False)
    out = run_pipeline(tmp_path / "run", tmp_path / "plans.csv", {
        "data": {"target": "plan", "drop_columns": []}, "compare": {"models": ["lr", "dt"], "fold": 3,
                                                                     "sort_metric": "Macro F1"},
        "tune": {"enabled": False}, "reports": {"plots": []}})
    board = pd.read_csv(tmp_path / "run/reports/model_comparison.csv")
    assert "Macro F1" in board.columns and out["summary"]["n_classes"] == 3
    assert "Macro F1" in out["summary"]["stages"]["compare"]
    assert 0 < out["metrics"]["f1_macro"] <= out["metrics"]["f1"] + 0.2 and "f1_macro" in out["summary"]["test_ci"]


def test_tiny_exam_is_flagged(tmp_path):
    """EXAM-3: the review's case, 40 rows with test_size 0.05 = 2 exam rows, gave AUC 1.0 / F1 0.0 silently."""
    df = churn_like(40, seed=4)
    df.to_csv(tmp_path / "tiny.csv", index=False)
    out = run_pipeline(tmp_path / "run", tmp_path / "tiny.csv", {
        "data": {"target": "churn", "drop_columns": ["customer_id"], "test_size": 0.05},
        "compare": {"models": ["lr"], "fold": 2}, "tune": {"enabled": False}, "reports": {"plots": []}})
    s = out["summary"]
    assert s["exam_small"] and any("too small to trust" in w for w in s["exam_warnings"])
    assert {"exam_small", "exam_warnings"} <= set(s["exam_keys"])
