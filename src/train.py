"""
STAGE 2 - TRAIN
1. setup()          -> builds the preprocessing pipeline from params.preprocess
2. compare          -> trains every model in params.compare.models with cross-validation
                       (one by one, so the leaderboard updates live)
3. tune_model()     -> searches better hyperparameters for the top tune.top_n models
                       (within tune.time_limit) and keeps the best
4. ensemble         -> optionally combines top models
5. finalize_model() -> retrains on ALL training rows and saves models/model.pkl
6. threshold        -> two-class only: picks the yes/no cut-off from out-of-fold predictions
                       on the TRAINING rows (the test set is never used for this)
7. plots            -> saves PNG charts to reports/plots/
Also writes models/schema.json: the columns, types and cut-off that predict.py checks against,
and models/background.csv: typical training rows that per-row explanations compare against.
"""
import json
import shutil
import time
from pathlib import Path

import pandas as pd

from checks import best_threshold, feature_schema, resolve_threshold_metric, skill_check, threshold_gain_share
from utils import LOWER_IS_BETTER, ROOT, fail, load_params, progress, pycaret_module, resolved_joins

t_start = time.time()
p = load_params()
if p["base"]["task"] == "forecast":   # time series: src/forecasting.py
    import forecasting
    forecasting.train(p)
    raise SystemExit(0)
b, d = p["base"], p["data"]
pre = dict(p.get("preprocess") or {})
cmp_, tune, ens = p["compare"], p.get("tune") or {}, p.get("ensemble") or {}
task, metric = b["task"], cmp_["sort_metric"]
pc = pycaret_module(task)

REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)
summary = {"task": task, "target": d["target"], "sort_metric": metric, "stages": {}, "warnings": []}
# models that get very slow on big tables (minutes become hours)
SLOW_MODELS = {"knn": "K Nearest Neighbors", "rbfsvm": "SVM (radial kernel)", "gpc": "Gaussian Process",
               "mlp": "Neural network (MLP)"}
BIG_DATA_ROWS = 50000
# the found yes/no cut-off must beat 50% in this share of resamples before we use it
MIN_GAIN_SHARE = 0.9


def save_summary():
    json.dump(summary, open(REPORTS / "summary.json", "w"), indent=2, default=str)


def cv_mean(df: pd.DataFrame) -> dict:
    """Mean row of a PyCaret score grid as {metric: value}."""
    row = df.loc["Mean"] if "Mean" in df.index else df.iloc[0]
    return {k: round(float(v), 4) for k, v in row.items() if isinstance(v, (int, float))}


# options that only exist for classification / regression
if task == "regression":
    for k in ("fix_imbalance", "fix_imbalance_method"):
        pre.pop(k, None)
else:
    for k in ("transform_target", "transform_target_method"):
        pre.pop(k, None)
# options PyCaret does not accept when their feature is switched off
if not pre.get("fix_imbalance"):
    pre.pop("fix_imbalance_method", None)

train = pd.read_csv(ROOT / "data/processed/train.csv")
checks_path = ROOT / "data/processed/checks.json"
summary["data_checks"] = json.load(open(checks_path)) if checks_path.exists() else {}

# The group / time column decides how rows are split into folds, but is NOT used as a feature
# (a customer id or a raw date would only let the model memorise).
split = d.get("split", "random")
split_col = d.get("group_column") if split == "group" else d.get("time_column") if split == "time" else None
split_values = train.pop(split_col) if split_col in train.columns else None

# ---------------------------------------------------------------- 1. setup
progress(8, "Building preprocessing pipeline")
print(f"\n=== SETUP ({task}) ===", flush=True)
setup_args = dict(data=train, target=d["target"], session_id=b["random_state"],
                  fold=cmp_.get("fold", 5), verbose=False, html=False)
if split == "group":
    # rows of one group never sit in both the training and the scoring part of a CV fold
    setup_args.update(fold_strategy="groupkfold", fold_groups=split_values.astype(str))
    # PyCaret also keeps 30% of the training rows aside, used only for the charts. Pick those rows by
    # group too, so no group is in both (its own random pick would mix them).
    from sklearn.model_selection import GroupShuffleSplit
    groups = split_values.astype(str)
    if groups.nunique() >= 3:
        tr_i, ho_i = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=b["random_state"])
                          .split(train, groups=groups))
        setup_args.update(data=train.iloc[tr_i], test_data=train.iloc[ho_i])
        pre.pop("train_size", None)
elif split == "time":
    # each CV fold trains on older rows and scores on newer rows (train.csv is sorted by time);
    # without shuffling, PyCaret's 30% chart hold-out is the newest rows, as it should be
    setup_args.update(fold_strategy="timeseries", data_split_shuffle=False, fold_shuffle=False,
                      data_split_stratify=False)
# free-text columns the user chose to keep as text (data.free_text: use) become word counts
text_features = summary["data_checks"].get("text_features") or []
text_features = [c for c in text_features if c in train.columns]
if text_features:
    setup_args["text_features"] = text_features
for k in [k for k in setup_args if k in pre]:
    print(f"  note: preprocess.{k} ignored, data.split: {split} sets it", flush=True)
    pre.pop(k)
# Yeo-Johnson (the default reshape method) fails on very large values, e.g. costs in the
# 10,000s: scipy's optimizer can't find a starting range ("BracketError"). If that happens,
# switch that reshape to "quantile", which works at any scale, and try again.
FALLBACKS = [("transform_target", "transform_target_method"), ("transformation", "transformation_method")]
summary["notes"] = []
while True:
    try:
        pc.setup(**setup_args, **pre)
        break
    except Exception as e:
        if "bracket" not in str(e).lower():
            raise
        switch = next((m for flag, m in FALLBACKS
                       if pre.get(flag) and pre.get(m, "yeo-johnson") == "yeo-johnson"), None)
        if not switch:
            raise
        pre[switch] = "quantile"
        note = f"{switch}: yeo-johnson failed on this data (values too large), switched to quantile"
        summary["notes"].append(note)
        print(f"  note: {note}", flush=True)
# PyCaret bug: with text labels (yes/no) it scores Recall/Precision/F1 as an average over BOTH
# classes, while evaluate.py scores the positive class only, so the two would not match.
# Replace them with positive-class versions (the positive class = the alphabetically last label).
if task == "classification" and train[d["target"]].nunique() == 2:
    from sklearn.metrics import f1_score, precision_score, recall_score
    for mid, mname, fn in [("recall", "Recall", recall_score), ("precision", "Prec.", precision_score),
                           ("f1", "F1", f1_score)]:
        pc.remove_metric(mid)
        pc.add_metric(mid, mname, fn, average="binary", pos_label=1, zero_division=0)

# ML-2: PyCaret's F1 for 3+ answers is weighted by class size, so a rare answer hardly counts. Macro F1 gives
# every answer the same weight ("do well on every answer, also the rare ones").
if task == "classification":
    from sklearn.metrics import f1_score
    pc.add_metric("f1_macro", "Macro F1", f1_score, average="macro", zero_division=0)
    summary["n_classes"] = int(train[d["target"]].nunique())   # 3+: the UI labels F1 as "weighted"

steps = [name for name, _ in pc.get_config("pipeline").steps]
print("Preprocessing steps:", steps, flush=True)
summary.update(preprocessing_steps=steps, train_rows=len(train),
               features_after_preprocessing=int(pc.get_config("X_train_transformed").shape[1]))
save_summary()

# ---------------------------------------------------------------- 2. compare
print("\n=== COMPARE MODELS ===", flush=True)
catalog = pc.models()
if cmp_.get("models"):
    model_ids = list(cmp_["models"])
else:  # null = all "turbo" models (PyCaret's default set), minus exclude
    model_ids = [m for m in catalog.index if catalog.loc[m, "Turbo"]]
    model_ids = [m for m in model_ids if m not in (cmp_.get("exclude") or [])]

unknown = [m for m in model_ids if m not in catalog.index]
if unknown:
    print(f"  note: unknown model ids skipped {unknown}. Available: {list(catalog.index)}", flush=True)
    model_ids = [m for m in model_ids if m in catalog.index]

# ---- optional per-model settings (compare.model_params) ----
internal = pc.models(internal=True)
model_params = {m: dict(v) for m, v in (cmp_.get("model_params") or {}).items() if v}
FREE_KWARGS = {"lightgbm", "xgboost", "catboost"}   # these accept extra/alias settings
for m, prm in model_params.items():
    if m not in internal.index or m in FREE_KWARGS:
        continue
    try:
        valid = set(internal.loc[m, "Class"]().get_params().keys())
    except Exception:
        continue
    bad = [k for k in prm if k not in valid]
    if bad:
        fail(f"compare.model_params.{m}: unknown setting(s) {bad}. "
             f"Settings this model accepts: {sorted(valid)}")
if model_params:
    summary["model_params"] = model_params
    print(f"Custom model settings: {model_params}", flush=True)

if len(train) > BIG_DATA_ROWS:
    slow = [SLOW_MODELS[m] for m in model_ids if m in SLOW_MODELS]
    if slow:
        w = (f"{', '.join(slow)} can take hours on {len(train):,} rows. Remove them from the model list, "
             "or try data.sample_rows (e.g. 20000) for a quick first look.")
        summary["warnings"].append(w)
        print(f"  WARNING: {w}", flush=True)
    if pre.get("fix_imbalance"):
        w = (f"fix_imbalance creates extra rows in every fold, which is slow on {len(train):,} rows. "
             "Try without it first, or use the yes/no cut-off instead.")
        summary["warnings"].append(w)
        print(f"  WARNING: {w}", flush=True)

budget = cmp_.get("budget_time")
ascending = metric in LOWER_IS_BETTER
rows, trained = [], {}
for i, m in enumerate(model_ids):
    if budget and (time.time() - t_start) / 60 > budget:
        print(f"  budget_time of {budget} min reached, stopping comparison", flush=True)
        break
    name = catalog.loc[m, "Name"]
    progress(15 + 50 * i / max(len(model_ids), 1), f"Training {name} ({i + 1}/{len(model_ids)})")
    t0 = time.time()
    try:
        model = pc.create_model(m, verbose=False, **model_params.get(m, {}))
    except Exception as e:
        print(f"  {m} failed: {str(e).splitlines()[0]}", flush=True)
        continue
    scores = cv_mean(pc.pull())
    trained[m] = model
    label = f"{name} (custom)" if model_params.get(m) else name
    rows.append({"id": m, "Model": label, **scores, "TT (Sec)": round(time.time() - t0, 2)})
    lb = pd.DataFrame(rows).set_index("id").sort_values(metric, ascending=ascending)
    lb.to_csv(REPORTS / "model_comparison.csv")          # live leaderboard
    print(f"  {m:10s} {metric}={scores.get(metric)}", flush=True)

if not rows:
    raise SystemExit("No model could be trained. Check the log above.")

lb = pd.DataFrame(rows).set_index("id").sort_values(metric, ascending=ascending)
print(lb.to_string(), flush=True)
# ML-1: always score the dummy model (the most common answer / the average) with the same folds, so we can tell
# whether the winner learned anything. Shown in the race only if it was chosen.
dummy_cv = None
if "dummy" in lb.index:
    dummy_cv = {k: v for k, v in lb.loc["dummy"].items() if k not in ("Model", "TT (Sec)")}
elif "dummy" in catalog.index:
    try:
        pc.create_model("dummy", verbose=False)
        dummy_cv = cv_mean(pc.pull())
    except Exception as e:   # never fail a run over the check
        print(f"  note: could not score the dummy model: {str(e).splitlines()[0]}", flush=True)
n_select = max(1, ens.get("top_n", 3)) if ens.get("method") in ("blend", "stack") else 1
top = [trained[m] for m in lb.index[:n_select]]
best, best_id = top[0], lb.index[0]
summary["winner"] = {"id": best_id, "name": lb.loc[best_id, "Model"]}
summary["stages"]["compare"] = {k: v for k, v in lb.iloc[0].items() if k not in ("Model",)}
save_summary()
print(f"\nWinner: {type(best).__name__}", flush=True)

# ---------------------------------------------------------------- 3. tune
def better(a, b) -> bool:
    """True if score a beats score b for the chosen metric."""
    return a < b if ascending else a > b


if tune.get("enabled", False):
    print("\n=== TUNE ===", flush=True)
    n_tune = min(max(1, int(tune.get("top_n", 1))), len(lb))
    limit = tune.get("time_limit")
    deadline = time.time() + float(limit) * 60 if limit else None
    ALIASES = {"feature_fraction": "colsample_bytree", "bagging_fraction": "subsample",
               "bagging_freq": "subsample_freq", "min_child_samples": "min_data_in_leaf"}
    kept, tuning = {}, []   # model id -> (model, CV scores); one row per model for the summary
    for j, mid in enumerate(lb.index[:n_tune]):
        name = lb.loc[mid, "Model"]
        before = {k: v for k, v in lb.loc[mid].items() if k not in ("Model", "TT (Sec)")}
        row = {"id": mid, "name": name, "before": before.get(metric), "after": None, "kept": "original"}
        tuning.append(row)
        kept[mid] = (trained[mid], before)
        n_iter = int(tune.get("n_iter", 10))
        if deadline:
            # each try costs about as long as the model took in the comparison (same folds)
            per_try = max(float(lb.loc[mid, "TT (Sec)"]), 0.1)
            fits = int((deadline - time.time()) // per_try)
            if fits < 2:
                row["skipped"] = f"tune.time_limit of {limit} min reached"
                print(f"  {mid}: skipped, {row['skipped']}", flush=True)
                continue
            if fits < n_iter:
                print(f"  {mid}: {n_iter} tries won't fit in tune.time_limit, doing {fits}", flush=True)
                n_iter = fits
        row["tries"] = n_iter
        progress(66 + 13 * j / n_tune, f"Tuning {name} ({n_iter} tries)")
        tune_args = dict(n_iter=n_iter, optimize=metric,
                         search_library=tune.get("search_library", "scikit-learn"),
                         search_algorithm=tune.get("search_algorithm"),
                         choose_better=False, verbose=False)   # we compare below, with the real CV scores
        search_space = tune.get("custom_grid")
        fixed = model_params.get(mid, {})
        if fixed:
            # settings the user fixed are removed from the search, so tuning can't change them
            locked = set(fixed) | {a for k, a in ALIASES.items() if k in fixed} | \
                     {k for k, a in ALIASES.items() if a in fixed}
            base_space = search_space or internal.loc[mid, "Tune Grid"]
            search_space = {k: v for k, v in base_space.items() if k not in locked}
            print(f"  {mid}: keeping your settings fixed while tuning: {sorted(fixed)}", flush=True)
            if not search_space:
                row["skipped"] = "every tunable setting is fixed by you"
                print(f"  {mid}: {row['skipped']}, tuning skipped", flush=True)
                continue
        if search_space:
            tune_args["custom_grid"] = search_space
        try:
            tuned = pc.tune_model(trained[mid], **tune_args)
        except Exception as e:   # e.g. a custom_grid meant for another model
            row["skipped"] = str(e).splitlines()[0]
            print(f"  {mid}: tuning failed: {row['skipped']}", flush=True)
            continue
        after = cv_mean(pc.pull())
        row["after"] = after.get(metric)
        if row["after"] is not None and (better(row["after"], row["before"]) or not tune.get("choose_better", True)):
            kept[mid], row["kept"] = (tuned, after), "tuned"
        print(f"  {mid:10s} {metric}: {row['before']} -> {row['after']}  (keeping the {row['kept']} model)",
              flush=True)
    summary["tuning"] = tuning
    # the best model after tuning wins (it can be a different one than before tuning)
    new_id = lb.index[0]
    for mid in kept:
        if better(kept[mid][1].get(metric, float("nan")), kept[new_id][1].get(metric, float("nan"))):
            new_id = mid
    if new_id != best_id:
        print(f"  after tuning, {lb.loc[new_id, 'Model']} beats {lb.loc[best_id, 'Model']}", flush=True)
        best_id = new_id
        summary["winner"] = {"id": best_id, "name": lb.loc[best_id, "Model"], "changed_by_tuning": True}
    best = kept[best_id][0]
    # the winner leads the team for blend/stack, followed by the next best from the comparison
    top = [best] + [kept.get(m, (trained[m],))[0] for m in lb.index[:n_select] if m != best_id][:n_select - 1]
    summary["stages"]["tune"] = kept[best_id][1]
    save_summary()

# ---------------------------------------------------------------- 4. ensemble
method = ens.get("method", "none")
if method and method != "none":
    progress(80, f"Ensemble: {method}")
    print(f"\n=== ENSEMBLE: {method} ===", flush=True)
    done = True
    if method == "blend" and len(top) > 1:
        best = pc.blend_models(top, optimize=metric, choose_better=True, verbose=False)
    elif method == "stack" and len(top) > 1:
        best = pc.stack_models(top, optimize=metric, choose_better=True, verbose=False)
    elif method in ("bagging", "boosting"):
        try:
            best = pc.ensemble_model(best, method=method.capitalize(), optimize=metric,
                                     choose_better=True, verbose=False)
        except Exception as e:  # some models cannot be boosted (e.g. no sample_weight)
            print(f"  skipped {method}: {str(e).splitlines()[0]}", flush=True)
            done = False
    else:
        print("  need top_n >= 2 and at least 2 trained models for blend/stack, skipped", flush=True)
        done = False
    if done:
        grid = pc.pull()
        summary["stages"]["ensemble"] = cv_mean(grid)
        save_summary()
        print(grid.loc[["Mean", "Std"]].to_string(), flush=True)

# ---------------------------------------------------------------- skill check (ML-1)
final_cv = next((summary["stages"][st] for st in ("ensemble", "tune", "compare") if summary["stages"].get(st)), {})
skill = skill_check(task, final_cv, dummy_cv, metric)
summary["skill"] = {"beats_dummy": skill["beats_dummy"], "dummy": skill["dummy"]}
summary["skill_warnings"] = [skill["warning"]] if skill["warning"] else []
if skill["warning"]:
    print(f"  WARNING: {skill['warning']}", flush=True)
save_summary()

# ---------------------------------------------------------------- 5. finalize
progress(88, "Retraining final model on all training data")
final = pc.finalize_model(best)
(ROOT / "models").mkdir(exist_ok=True)
pc.save_model(final, str(ROOT / "models/model"), verbose=False)

est = final.steps[-1][1] if hasattr(final, "steps") else final
try:
    params_out = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                  for k, v in est.get_params(deep=False).items()}
except Exception:
    params_out = {}
json.dump({"model": type(est).__name__, "params": params_out},
          open(REPORTS / "best_model.json", "w"), indent=2)
summary["final_model"] = type(est).__name__
print(f"\nSaved models/model.pkl  ({type(est).__name__})", flush=True)

# ---------------------------------------------------------------- 6. threshold
X_all, y_all = train.drop(columns=[d["target"]]), train[d["target"]]
schema = {"task": task, "target": d["target"], "features": feature_schema(X_all), "threshold": None,
          "joins": resolved_joins(d.get("joins")), "dayfirst": bool(d.get("dayfirst"))}
thr_cfg = p.get("threshold") or {}
if task == "classification" and y_all.nunique() == 2:
    pos = sorted(y_all.unique())[-1]
    schema["positive_label"] = str(pos)
    if thr_cfg.get("value") is not None:
        schema["threshold"] = float(thr_cfg["value"])
        summary["threshold"] = {"threshold": schema["threshold"], "source": "fixed by you (threshold.value)"}
        print(f"\nUsing your yes/no cut-off: {schema['threshold']}", flush=True)
    elif thr_cfg.get("optimize", True) and not skill["beats_dummy"]:
        # moving the cut-off of a model without skill just makes it say "yes" to (almost) everyone (ML-1)
        schema["threshold"] = 0.5
        summary["threshold"] = {"threshold": 0.5, "source": "kept 50%: the model does not beat guessing "
                                                            "(see the warning), so moving the cut-off can't help"}
        print("\nKeeping the 50% cut-off: the model does not beat the dummy model", flush=True)
    elif thr_cfg.get("optimize", True) and hasattr(final, "predict_proba"):
        progress(89, "Finding the best yes/no cut-off")
        print("\n=== THRESHOLD ===", flush=True)
        from sklearn.base import clone
        from sklearn.model_selection import GroupKFold, StratifiedKFold, TimeSeriesSplit
        tmetric = resolve_threshold_metric(thr_cfg.get("metric", "auto"), metric)
        max_rows = int(thr_cfg.get("max_rows", 100000))
        Xs, ys, gs = X_all, y_all, split_values
        if len(Xs) > max_rows:   # keep it affordable on big data
            idx = Xs.index[-max_rows:] if split == "time" else \
                Xs.sample(max_rows, random_state=b["random_state"]).index
            Xs, ys = Xs.loc[idx], ys.loc[idx]
            gs = gs.loc[idx] if gs is not None else None
        k = max(2, min(cmp_.get("fold", 5), 5))
        if split == "group":
            folds = GroupKFold(k).split(Xs, ys, groups=gs.astype(str))
        elif split == "time":
            folds = TimeSeriesSplit(k).split(Xs)
        else:
            folds = StratifiedKFold(k, shuffle=True, random_state=b["random_state"]).split(Xs, ys)
        oof = pd.Series(float("nan"), index=Xs.index)
        try:
            for tr, va in folds:
                m = clone(final).fit(Xs.iloc[tr], ys.iloc[tr])
                oof.iloc[va] = m.predict_proba(Xs.iloc[va])[:, 1]
            mask = oof.notna()
            res = best_threshold((ys[mask] == pos).values, oof[mask].values, metric=tmetric)
            # Only move away from 0.5 when it clearly helps AND the gain holds up when the rows are
            # resampled. On small data a cut-off can win by luck and then lose on the test set.
            # Also keep 50% when it is itself among the near-best cut-offs (good_range).
            yt_, pt_ = (ys[mask] == pos).values, oof[mask].values
            gain_share = None
            near_best = res["good_range"][0] <= 0.5 <= res["good_range"][1]
            use = res["score"] > res["default_score"] + 0.005 and not near_best
            if use:
                gain_share = threshold_gain_share(yt_, pt_, res["threshold"], tmetric, seed=b["random_state"])
                use = gain_share >= MIN_GAIN_SHARE
            schema["threshold"] = res["threshold"] if use else 0.5
            source = ("optimized on training data (cross-validation)" if use
                      else "kept 50%: it scores almost as well as the best cut-off" if near_best
                      else "kept 50%: moving it did not help" if gain_share is None
                      else f"kept 50%: the gain was not reliable (won in {gain_share:.0%} of resamples)")
            summary["threshold"] = {**res, "threshold": schema["threshold"], "best_found": res["threshold"],
                                    "source": source, "gain_share": gain_share, "rows_used": int(mask.sum())}
            print(f"  {tmetric} at 0.50 = {res['default_score']}, at {res['threshold']:.2f} = {res['score']}"
                  f" (good range {res['good_range']}, won in {gain_share} of resamples)"
                  f"  -> using {schema['threshold']}", flush=True)
        except Exception as e:  # never fail a whole run over the cut-off
            print(f"  threshold search skipped: {str(e).splitlines()[0]}", flush=True)
            summary["notes"].append(f"yes/no cut-off search skipped ({str(e).splitlines()[0]}), using 50%")
json.dump(schema, open(ROOT / "models/schema.json", "w"), indent=2)
# typical training rows: "why this prediction?" swaps a row's values for these (src/explain.py)
X_all.sample(min(100, len(X_all)), random_state=b["random_state"]).to_csv(ROOT / "models/background.csv",
                                                                         index=False)
save_summary()

# ---------------------------------------------------------------- 7. plots
plots = (p.get("reports") or {}).get("plots") or []
plot_dir = REPORTS / "plots"
plot_dir.mkdir(exist_ok=True)          # always exists, so DVC is happy even with no plots
for i, name in enumerate(plots):
    progress(91 + 5 * i / max(len(plots), 1), f"Drawing plot: {name}")
    try:
        path = pc.plot_model(best, plot=name, save=True, verbose=False)
        shutil.move(path, plot_dir / Path(path).name)
        print(f"  plot saved: reports/plots/{Path(path).name}", flush=True)
    except Exception as e:
        print(f"  plot '{name}' not available for this model: {str(e).splitlines()[0]}", flush=True)

summary["train_seconds"] = round(time.time() - t_start, 1)
save_summary()
