"""Small helpers shared by all pipeline stages."""
import importlib
import os
import sys
from pathlib import Path

import yaml

from checks import FREE_TEXT_ACTIONS, LEAKAGE_ACTIONS, SPLIT_METHODS, THRESHOLD_METRICS, join_errors

# Where the code lives (this repo)
CODE_ROOT = Path(__file__).resolve().parent.parent
# Where params.yaml is read from and data/processed, models/, reports/ are written.
#   - CLI / DVC: the repo itself
#   - API / UI: each training job gets its own folder (runs/<job_id>/), passed via env var
ROOT = Path(os.environ.get("PIPELINE_RUN_DIR", CODE_ROOT)).resolve()

VALID_TASKS = ("classification", "regression", "forecast")
CLASSIFICATION_METRICS = {"Accuracy", "AUC", "Recall", "Prec.", "F1", "Macro F1", "Kappa", "MCC"}
REGRESSION_METRICS = {"MAE", "MSE", "RMSE", "R2", "RMSLE", "MAPE"}
LOWER_IS_BETTER = {"MAE", "MSE", "RMSE", "RMSLE", "MAPE"}


def load_params(path: str = "params.yaml") -> dict:
    with open(ROOT / path) as f:
        params = yaml.safe_load(f)
    validate(params)
    return params


def fail(msg: str):
    print(f"\n[CONFIG ERROR] {msg}\n", file=sys.stderr, flush=True)
    sys.exit(1)


def config_errors(p: dict) -> list:
    """Returns a list of human-readable problems with a params dict (empty = OK)."""
    errors = []
    base = p.get("base") or {}
    task = base.get("task")
    if task not in VALID_TASKS:
        errors.append(f"base.task must be one of {list(VALID_TASKS)}, got '{task}'")
        return errors
    if task == "forecast":   # its own section; the PyCaret options below don't apply
        from forecasting import config_errors as forecast_errors
        joins = join_errors((p.get("data") or {}).get("joins"))
        if not isinstance((p.get("data") or {}).get("dayfirst", False), bool):
            joins.append("data.dayfirst must be true or false")
        if not (p.get("data") or {}).get("raw_path"):
            return ["data.raw_path is required (or give a dataset_id in the API)"] + forecast_errors(p) + joins
        return forecast_errors(p) + joins
    data = p.get("data") or {}
    if not data.get("target"):
        errors.append("data.target is required (the column you want to predict)")
    if not data.get("raw_path"):
        errors.append("data.raw_path is required (or give a dataset_id in the API)")
    ts = data.get("test_size", 0.2)
    if not isinstance(ts, (int, float)) or not 0 < ts < 1:
        errors.append(f"data.test_size must be between 0 and 1, got {ts}")
    split = data.get("split", "random")
    if split not in SPLIT_METHODS:
        errors.append(f"data.split must be one of {list(SPLIT_METHODS)}, got '{split}'")
    for method in ("group", "time"):
        col = data.get(f"{method}_column")
        if split == method and not col:
            errors.append(f"data.split is '{method}', so data.{method}_column is required")
        if split == method and col and col == data.get("target"):
            errors.append(f"data.{method}_column cannot be the target column")
    if not isinstance(data.get("drop_ids", True), bool):
        errors.append(f"data.drop_ids must be true or false, got {data.get('drop_ids')!r}")
    if not isinstance(data.get("dayfirst", False), bool):
        errors.append(f"data.dayfirst must be true or false, got {data.get('dayfirst')}")
    if data.get("leakage_check", "warn") not in LEAKAGE_ACTIONS:
        errors.append(f"data.leakage_check must be one of {list(LEAKAGE_ACTIONS)}")
    if data.get("free_text", "drop") not in FREE_TEXT_ACTIONS:
        errors.append(f"data.free_text must be one of {list(FREE_TEXT_ACTIONS)}, got '{data.get('free_text')}'")
    sr = data.get("sample_rows")
    if sr is not None and (not isinstance(sr, int) or isinstance(sr, bool) or sr < 100):
        errors.append(f"data.sample_rows must be a whole number of at least 100 (or null for all rows), got {sr}")
    errors += join_errors(data.get("joins"))
    sens = data.get("sensitive_columns") or []
    if not isinstance(sens, list) or not all(isinstance(c, str) for c in sens):
        errors.append("data.sensitive_columns must be a list of column names, e.g. [gender, age]")
    elif data.get("target") in sens:
        errors.append("data.sensitive_columns cannot contain the target column")
    lt = data.get("leakage_threshold", 0.98)
    if not isinstance(lt, (int, float)) or not 0.5 < lt <= 1:
        errors.append(f"data.leakage_threshold must be between 0.5 and 1, got {lt}")
    thr = p.get("threshold") or {}
    if thr.get("metric", "auto") not in THRESHOLD_METRICS:
        errors.append(f"threshold.metric must be one of {list(THRESHOLD_METRICS)}")
    fixed = thr.get("value")
    if fixed is not None and (not isinstance(fixed, (int, float)) or not 0 < fixed < 1):
        errors.append(f"threshold.value must be between 0 and 1 (or null), got {fixed}")
    cmp_ = p.get("compare") or {}
    metric = cmp_.get("sort_metric")
    allowed = CLASSIFICATION_METRICS if task == "classification" else REGRESSION_METRICS
    if not metric:
        errors.append("compare.sort_metric is required")
    elif metric not in allowed:
        errors.append(f"compare.sort_metric '{metric}' is not valid for {task}. "
                      f"Use one of: {sorted(allowed)}")
    models = cmp_.get("models")
    if models is not None and (not isinstance(models, list) or len(models) == 0):
        errors.append("compare.models must be a non-empty list, or null for all models")
    from model_catalog import model_errors, param_errors   # VAL-1/VAL-2: refused here, not ignored in training
    errors += model_errors(task, models, cmp_.get("exclude"), cmp_.get("model_params"))
    errors += param_errors(task, cmp_.get("model_params"))
    mp = cmp_.get("model_params")
    if mp is not None:
        if not isinstance(mp, dict) or not all(isinstance(v, dict) for v in mp.values()):
            errors.append("compare.model_params must look like {model_id: {setting: value}}, "
                          "e.g. {rf: {n_estimators: 500}}")
        elif isinstance(models, list):
            extra = [m for m in mp if m not in models]
            if extra:
                errors.append(f"compare.model_params has settings for {extra}, but they are not in "
                              f"compare.models {models}. Add them to models or remove their settings.")
    fold = cmp_.get("fold", 5)
    if not isinstance(fold, int) or fold < 2:
        errors.append(f"compare.fold must be an integer >= 2, got {fold}")
    tune = p.get("tune") or {}
    tn = tune.get("top_n", 1)
    if not isinstance(tn, int) or isinstance(tn, bool) or tn < 1:
        errors.append(f"tune.top_n must be a whole number >= 1, got {tn}")
    tl = tune.get("time_limit")
    if tl is not None and (not isinstance(tl, (int, float)) or isinstance(tl, bool) or tl <= 0):
        errors.append(f"tune.time_limit must be a number of minutes > 0 (or null for no limit), got {tl}")
    pre = p.get("preprocess") or {}
    if pre.get("polynomial_features") and pre.get("feature_selection"):
        errors.append("polynomial_features and feature_selection cannot both be true "
                      "(PyCaret 3.x bug). Use polynomial_features + remove_multicollinearity instead.")
    if pre.get("polynomial_features") and pre.get("remove_outliers"):
        errors.append("polynomial_features and remove_outliers cannot both be true (PyCaret 3.x "
                      "bug in finalize_model). For regression try transform_target instead.")
    if task == "classification" and pre.get("transform_target"):
        errors.append("transform_target only works for regression")
    ens = p.get("ensemble") or {}
    if ens.get("method", "none") not in ("none", "blend", "stack", "bagging", "boosting"):
        errors.append(f"ensemble.method '{ens.get('method')}' is not valid")
    return errors


def validate(p: dict):
    errors = config_errors(p)
    if errors:
        fail("\n  - ".join([""] + errors).lstrip("\n"))


def progress(pct: float, message: str):
    """Machine-readable progress line. The API reads these; on the CLI they're just log lines."""
    print(f"@@PROGRESS {int(pct)} {message}", flush=True)


def exam_print(*parts):
    """Output about the final exam (scores, per-class report, fairness lines). It goes to reports/exam_log.txt,
    which the API shows only after the exam is unlocked (EXAM-1); the shared run log would leak it.
    On the command line (no API job) it is printed as well."""
    text = " ".join(str(x) for x in parts)
    (ROOT / "reports").mkdir(exist_ok=True)
    with open(ROOT / "reports/exam_log.txt", "a") as f:
        f.write(text + "\n")
    if not os.environ.get("AUTOML_JOB_ID"):
        print(text, flush=True)


def start_exam_log():
    (ROOT / "reports/exam_plots").mkdir(parents=True, exist_ok=True)   # always exists, so DVC is happy
    (ROOT / "reports/exam_log.txt").write_text("")
    if os.environ.get("AUTOML_JOB_ID"):
        print("Exam details are kept with the results (shown once the exam score is revealed).", flush=True)


def pycaret_module(task: str):
    """Returns pycaret.classification or pycaret.regression."""
    return importlib.import_module(f"pycaret.{task}")


def load_schema(run_root: Path = None):
    """models/schema.json written by train.py (None for models trained before it existed)."""
    import json
    f = Path(run_root or ROOT) / "models/schema.json"
    return json.loads(f.read_text()) if f.exists() else None


def predict_frame(pc, model, df, schema: dict = None, target: str = None, explain: int = 0,
                  run_root: Path = None, explain_method: str = "auto"):
    """
    Checks the columns of df against the training schema, then predicts.
    Uses the saved yes/no cut-off for two-class models. Returns (predictions_df, notes).
    Raises ValueError with a plain-English message if the columns don't fit the model.
    Notes include drift warnings: values far from what the model saw in training.
    explain > 0: the first `explain` rows also get reason_1..3 columns (see src/explain.py);
    the structured reasons are in out.attrs["reasons"].
    out.attrs["drift_rows"]: 1 per row with a value the model never saw in training, else 0.
    """
    from checks import check_columns, drift_report, unusual_rows
    notes, unusual = [], None
    target = target or (schema or {}).get("target")
    if target and target in df.columns:
        df = df.drop(columns=[target])
    if schema and schema.get("joins"):
        df, joined = rejoin(df, schema)
        notes += joined
    if schema:
        df, more = check_columns(df, schema["features"])
        notes += more + drift_report(df, schema["features"])
        unusual = unusual_rows(df, schema["features"])
    thr = (schema or {}).get("threshold")
    kw = {"probability_threshold": thr} if thr is not None else {}
    out = pc.predict_model(model, data=df, verbose=False, **kw)
    out.attrs["drift_rows"] = [] if unusual is None else [int(u) for u in unusual]
    if explain:
        if not schema:
            raise ValueError("explanations need models/schema.json; train the model again with this version")
        n = min(explain, len(df))
        if n < len(df):
            notes.append(f"reasons given for the first {n} of {len(df)} rows (it re-predicts each row many times)")
        reasons, kind, method = explain_frame(model, df.iloc[:n], schema, run_root, method=explain_method)
        if method.startswith("swap") and explain_method == "shap":
            notes.append(f"exact SHAP not possible here ({method[6:-1]}); used the column-swap reasons instead")
        from explain import reason_text
        for k in range(3):
            out[f"reason_{k + 1}"] = [reason_text(r[k], kind) if i < n and k < len(r) else None
                                      for i, r in enumerate(reasons + [[]] * (len(df) - n))]
        out.attrs["reasons"] = reasons
        out.attrs["reason_kind"] = kind
        out.attrs["reason_method"] = method.split(" ")[0]
    return out, notes


def resolved_joins(joins) -> list:
    """data.joins with absolute file paths (stored in models/schema.json for prediction later)."""
    out = []
    for j in joins or []:
        path = Path(j["path"])
        out.append({**j, "path": str(path if path.is_absolute() else (ROOT / path).resolve())})
    return out


def rejoin(df, schema: dict):
    """New rows get the same columns from the joined files as the training data did (data.joins), unless
    they already have them. Returns (df, notes)."""
    from checks import apply_joins
    expected = {c["name"] for c in schema.get("features", [])}
    if expected and expected <= set(df.columns):
        return df, []
    notes = []
    out = apply_joins(df, schema["joins"], notes=notes, dayfirst=bool(schema.get("dayfirst")))
    return out, [n for n in notes if not n.startswith("joined ")]


def explain_frame(model, X, schema: dict, run_root: Path = None, background_rows: int = 30, method: str = "auto"):
    """Top 3 reasons per row (src/explain.py), against typical training rows saved by train.py.
    method: 'swap' (any model), 'shap' (exact, tree models, needs the shap extra), 'auto' (shap when possible).
    Returns (reasons, kind, method_used): kind 'chance' = effects on the chance (0-1), 'value' = target's unit."""
    import pandas as pd
    from checks import check_columns
    from explain import explain_rows
    f = Path(run_root or ROOT) / "models/background.csv"
    if not f.exists():
        raise ValueError("this model was trained before explanations existed (no models/background.csv); "
                         "train it again to get reasons")
    bg, _ = check_columns(pd.read_csv(f), schema["features"])
    bg = bg.sample(min(background_rows, len(bg)), random_state=0)
    kind = "value" if schema["task"] == "regression" else "chance"
    why_not = "not requested"
    if method in ("auto", "shap"):
        from explain import shap_rows
        try:
            return shap_rows(model, X, bg, schema["task"]), kind, "shap"
        except ImportError:
            why_not = "shap is not installed: uv sync --extra shap"
        except Exception as e:   # not a tree model, or an unusual pipeline
            why_not = str(e).splitlines()[0][:120]
    if schema["task"] == "regression":
        fn = lambda d: model.predict(d)   # noqa: E731
    elif schema.get("positive_label") is not None:   # two-class: the chance of the positive class
        fn = lambda d: model.predict_proba(d)[:, 1]   # noqa: E731
    else:
        fn = lambda d: model.predict_proba(d)   # noqa: E731
    return explain_rows(fn, X, bg), kind, f"swap ({why_not})"


# =====================================================================
# Run manifest + MLflow (ISSUES E-2: every run, CLI or UI, can be traced and reproduced)
# =====================================================================
def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(p: dict):
    """reports/manifest.json: exactly which data, settings, code and library versions made this run.
    Two runs with the same manifest should give the same scores (fixed random_state)."""
    import hashlib
    import json
    import platform
    from datetime import datetime, timezone
    from importlib import metadata
    code = hashlib.sha256()
    for f in sorted((CODE_ROOT / "src").glob("*.py")):
        code.update(f.read_bytes())
    versions = {"python": platform.python_version()}
    for pkg in ("pycaret", "scikit-learn", "numpy", "pandas", "lightgbm", "autogluon.timeseries", "timesfm", "torch"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    raw = Path(p["data"]["raw_path"])
    raw = raw if raw.is_absolute() else ROOT / raw
    manifest = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "data": {"path": str(raw), "sha256": _sha256(raw), "bytes": raw.stat().st_size},
                "joined_files": {str(j["path"]): _sha256(Path(j["path"]) if Path(j["path"]).is_absolute() else ROOT / j["path"])
                                 for j in (p["data"].get("joins") or [])
                                 if (Path(j["path"]) if Path(j["path"]).is_absolute() else ROOT / j["path"]).exists()},
                "params_sha256": hashlib.sha256(json.dumps(p, sort_keys=True, default=str).encode()).hexdigest(),
                "code_sha256": code.hexdigest(), "versions": versions}
    (ROOT / "reports").mkdir(exist_ok=True)
    json.dump(manifest, open(ROOT / "reports/manifest.json", "w"), indent=2)


def log_to_mlflow(p: dict):
    """With mlflow_uri set (configuration.json or AUTOML_MLFLOW_URI) (e.g. file:./mlruns or http://mlflow:5000) and mlflow installed
    (uv sync --extra tracking), log params, test scores and the run's files. Never fails the run."""
    import settings
    uri = settings.load().get("mlflow_uri")   # configuration.json or AUTOML_MLFLOW_URI
    if not uri:
        return
    import json
    try:
        import mlflow
    except ImportError:
        print("note: mlflow_uri is set but mlflow is not installed (uv sync --extra tracking)")
        return
    try:
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(f"candor-{p['data']['target']}")
        flat = {}

        def walk(d, prefix=""):
            for k, v in d.items():
                if isinstance(v, dict):
                    walk(v, f"{prefix}{k}.")
                else:
                    flat[f"{prefix}{k}"] = str(v)[:500]
        walk(p)
        with mlflow.start_run(run_name=os.environ.get("AUTOML_JOB_ID") or ROOT.name):
            mlflow.log_params(flat)
            m = json.loads((ROOT / "reports/metrics.json").read_text())
            mlflow.log_metrics({f"test_{k}": float(v) for k, v in m.items() if isinstance(v, (int, float))})
            for f in ("params.yaml", "reports/summary.json", "reports/manifest.json", "models/schema.json"):
                if (ROOT / f).exists():
                    mlflow.log_artifact(str(ROOT / f))
        print(f"logged to MLflow ({uri})")
    except Exception as e:   # tracking is a convenience: never fail a finished run because of it
        print(f"note: MLflow logging failed: {str(e).splitlines()[0]}")
