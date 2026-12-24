"""
STAGE 3 - EVALUATE
Scores the saved model on the test set it has NEVER seen.
Output: reports/metrics.json (shown by `dvc metrics show`)
Two-class models are scored at the yes/no cut-off chosen in train.py (models/schema.json).
Each score also gets a 95% confidence range (bootstrap), saved in reports/summary.json.
With data.sensitive_columns, the scores are also broken down per group (fairness report).
"""
import json

import numpy as np
import pandas as pd
from sklearn import metrics

from checks import (bootstrap_ci, classification_scores, drift_report, exam_skill_warnings, group_report,
                    small_exam_warnings)
from utils import (ROOT, exam_print, load_params, load_schema, log_to_mlflow, predict_frame, pycaret_module, progress,
                   start_exam_log)

p = load_params()
if p["base"]["task"] == "forecast":   # time series: src/forecasting.py
    import forecasting
    forecasting.evaluate(p)
    raise SystemExit(0)
task, target = p["base"]["task"], p["data"]["target"]
pc = pycaret_module(task)
progress(97, "Final exam on the test data")
start_exam_log()

model = pc.load_model(str(ROOT / "models/model"), verbose=False)
test = pd.read_csv(ROOT / "data/processed/test.csv")
schema = load_schema()
X, y_true = test.drop(columns=[target]), test[target]
pred_df, _ = predict_frame(pc, model, X, schema, target=target)
X = X[[c["name"] for c in schema["features"]]] if schema else X
y_pred = pred_df["prediction_label"]
threshold = (schema or {}).get("threshold")
(ROOT / "reports").mkdir(exist_ok=True)
sample = pd.DataFrame({"actual": y_true.values, "predicted": y_pred.values})
if "prediction_score" in pred_df:
    sample["confidence"] = pred_df["prediction_score"].values
sample.head(200).to_csv(ROOT / "reports/test_predictions.csv", index=False)

if task == "classification":
    avg = "binary" if y_true.nunique() == 2 else "weighted"
    pos = sorted(y_true.unique())[-1] if avg == "binary" else 1
    # 3+ answers: f1 is weighted by class size, f1_macro counts every answer the same (ML-2)
    scores = classification_scores(y_true, y_pred, pos=pos if avg == "binary" else None)
    proba = None
    try:
        proba = model.predict_proba(X)
        if avg == "binary":
            scores["auc"] = metrics.roc_auc_score(y_true == pos, proba[:, 1])
        else:
            scores["auc"] = metrics.roc_auc_score(y_true, proba, multi_class="ovr",
                                                  labels=sorted(y_true.unique()))
    except Exception:
        pass
    exam_print(metrics.classification_report(y_true, y_pred, zero_division=0))
    # what the same model would have scored with the plain 50% cut-off (for comparison only)
    at_default = None
    if avg == "binary" and threshold not in (None, 0.5) and proba is not None:
        yt, p50 = (y_true == pos).values, proba[:, 1] >= 0.5
        at_default = {"precision": metrics.precision_score(yt, p50, zero_division=0),
                      "recall": metrics.recall_score(yt, p50, zero_division=0),
                      "f1": metrics.f1_score(yt, p50, zero_division=0)}
        at_default = {k: round(float(v), 4) for k, v in at_default.items()}
        exam_print(f"With the default 50% cut-off it would have been: {at_default}")
    yt, yp = ((y_true == pos).values, (y_pred == pos).values) if avg == "binary" else (y_true.values, y_pred.values)
    score_fns = {"accuracy": metrics.accuracy_score}
    if avg == "binary":
        score_fns.update(precision=lambda a, b: metrics.precision_score(a, b, zero_division=0),
                         recall=lambda a, b: metrics.recall_score(a, b, zero_division=0),
                         f1=lambda a, b: metrics.f1_score(a, b, zero_division=0))
    else:
        score_fns["f1"] = lambda a, b: metrics.f1_score(a, b, average="weighted", zero_division=0)
    score_fns["f1_macro"] = lambda a, b: metrics.f1_score(a, b, average="macro", zero_division=0)
else:
    scores = {
        "rmse": float(np.sqrt(metrics.mean_squared_error(y_true, y_pred))),
        "mae": metrics.mean_absolute_error(y_true, y_pred),
        "r2": metrics.r2_score(y_true, y_pred),
        "mape": metrics.mean_absolute_percentage_error(y_true, y_pred),
    }
    yt, yp = y_true.values.astype(float), y_pred.values.astype(float)
    score_fns = {"rmse": lambda a, b: float(np.sqrt(metrics.mean_squared_error(a, b))),
                 "mae": metrics.mean_absolute_error, "r2": metrics.r2_score}

scores = {k: round(float(v), 4) for k, v in scores.items()}
(ROOT / "reports").mkdir(exist_ok=True)
json.dump(scores, open(ROOT / "reports/metrics.json", "w"), indent=2)

# Facts about the test set for the UI (which class is "positive", how rare it is)
summary_path = ROOT / "reports/summary.json"
summary = json.load(open(summary_path)) if summary_path.exists() else {}
summary["test_rows"] = int(len(test))   # the size of the exam, not a score: stays visible while locked
# every key computed from the test rows: listed in the summary so the API hides them while the exam is locked
# (EXAM-1). Add new test-derived keys here.
EXAM_KEYS = ["test_drift", "test_ci", "test_scores_at_50pct", "fairness", "test_class_counts", "positive_rate",
             "majority_baseline_accuracy", "exam_warnings", "exam_small"]
# does the exam data look like the training data? (matters most for the time split: the newest rows)
summary["test_drift"] = drift_report(X, schema["features"]) if schema else []
progress(98, "Working out how sure we can be of the scores")
n_boot = 500 if len(test) <= 20000 else 200
# group split: re-sample whole groups, since rows of one customer are right or wrong together (ML-4)
gcol = p["data"].get("group_column") if p["data"].get("split") == "group" else None
boot_groups = test[gcol].values if gcol and gcol in test.columns else None
summary["test_ci_method"] = f"whole groups of '{gcol}'" if boot_groups is not None else "single rows"
summary["test_ci"] = {k: bootstrap_ci(fn, yt, yp, n=n_boot, groups=boot_groups) for k, fn in score_fns.items()}
summary["exam_warnings"] = []
if task == "classification" and avg == "binary" and proba is not None:
    # ML-1: could the exam score be a coin flip? does the model flag almost everyone?
    summary["test_ci"]["auc"] = bootstrap_ci(metrics.roc_auc_score, yt, proba[:, 1], n=n_boot, groups=boot_groups)
    summary["exam_warnings"] += exam_skill_warnings(summary["test_ci"]["auc"], float(yp.mean()), float(yt.mean()),
                                                    str(pos))
if task == "classification":
    summary["threshold_used"] = threshold if avg == "binary" else None
    if at_default:
        summary["test_scores_at_50pct"] = at_default
# fairness: the same test predictions, per group of each sensitive column
groups_path = ROOT / "data/processed/test_groups.csv"
sensitive = p["data"].get("sensitive_columns") or []
summary["fairness"] = []
if sensitive and groups_path.exists():
    groups = pd.read_csv(groups_path)
    positive = pos if task == "classification" and avg == "binary" else None
    for c in sensitive:
        if c in groups.columns:
            summary["fairness"].append(group_report(y_true.values, y_pred.values, groups[c], task,
                                                    positive=positive, column=c))
    for r in summary["fairness"]:
        for w in r["warnings"]:
            exam_print(f"FAIRNESS: {w}")
if task == "classification":
    counts = y_true.value_counts()
    summary["test_class_counts"] = {str(k): int(v) for k, v in counts.items()}
    if avg == "binary":
        summary["positive_label"] = str(pos)
        summary["positive_rate"] = round(float((y_true == pos).mean()), 4)
    # accuracy of a "model" that always predicts the most common answer
    summary["majority_baseline_accuracy"] = round(float(counts.max() / len(y_true)), 4)
# EXAM-3: too few exam rows (or rows of the rarer answer) to trust the scores
small = small_exam_warnings(len(test), summary.get("test_class_counts"))
summary["exam_warnings"] = small + summary["exam_warnings"]
summary["exam_small"] = bool(small)
summary["exam_keys"] = [k for k in EXAM_KEYS if k in summary]
json.dump(summary, open(summary_path, "w"), indent=2)
exam_print("TEST SCORES:", scores)
log_to_mlflow(p)
progress(100, "Done")
