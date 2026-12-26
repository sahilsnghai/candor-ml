"""
Forecasting (base.task: forecast): predict the next `forecast.horizon` values of one or many series.

Called by the normal stage scripts (ingest.py, train.py, evaluate.py, predict.py), so the CLI, DVC and
the API run exactly the same code as for classification / regression.

  ingest:   read, parse dates, one row per series per time step, fill gaps, hold out the LAST
            `horizon` steps of every series as the exam
  train:    AutoGluon races the chosen models on backtests inside the training part only
            (the exam is never used to choose), then keeps the best one or a weighted team
  evaluate: forecast the exam steps from the training history and score them
  predict:  forecast the steps after the end of any history file

Models: classic (seasonal naive, ETS, Theta, ARIMA), machine learning (LightGBM on lags), and zero-shot
foundation models: Chronos-Bolt and Chronos-2 (Amazon, via AutoGluon) and TimesFM 3 (Google).
Needs the optional extra:  uv sync --extra timeseries
"""
import json
import os
import shutil
from pathlib import Path
import time

import numpy as np

# quieter Hugging Face downloads (the "unauthenticated requests" notice and weight-loading bars are harmless)
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
import pandas as pd

from checks import apply_joins, bootstrap_ci, read_dates
from utils import ROOT, exam_print, fail, progress, resolved_joins, start_exam_log

ID, TS = "item_id", "timestamp"   # internal column names in data/processed/*.csv
SINGLE = "series"                 # item_id used when there is only one series
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
LOW, HIGH = "0.1", "0.9"          # the 80% range shown to users

# friendly id -> (AutoGluon model key, hyperparameters, plain name)
MODELS = {
    "naive": ("Naive", {}, "Repeat the last value"),
    "seasonal_naive": ("SeasonalNaive", {}, "Repeat the last season"),
    "ets": ("ETS", {}, "Exponential smoothing (ETS)"),
    "theta": ("Theta", {}, "Theta"),
    "arima": ("AutoARIMA", {}, "ARIMA"),
    "lightgbm": ("RecursiveTabular", {}, "LightGBM on past values"),
    "direct_lightgbm": ("DirectTabular", {}, "LightGBM, one model per step ahead"),
    "auto_ets": ("ETS", {}, "Exponential smoothing (ETS)"),   # alias: AutoGluon's ETS already picks the form
    "auto_ces": ("AutoCES", {}, "Complex exponential smoothing (CES)"),
    "dynamic_theta": ("DynamicOptimizedTheta", {}, "Dynamic optimized Theta"),
    "npts": ("NPTS", {}, "NPTS (resamples similar past moments)"),
    "croston": ("CrostonSBA", {}, "Croston SBA (many zeros, e.g. spare parts)"),
    "adida": ("ADIDA", {}, "ADIDA (intermittent demand)"),
    "imapa": ("IMAPA", {}, "IMAPA (intermittent demand)"),
    "per_step_lightgbm": ("PerStepTabular", {}, "LightGBM per step (with covariates)"),
    "deepar": ("DeepAR", {}, "DeepAR (neural network)"),
    "tft": ("TemporalFusionTransformer", {}, "Temporal Fusion Transformer"),
    "patchtst": ("PatchTST", {}, "PatchTST (transformer)"),
    "tide": ("TiDE", {}, "TiDE (Google, trained on your data)"),
    "dlinear": ("DLinear", {}, "DLinear (trend + season, neural)"),
    "feedforward": ("SimpleFeedForward", {}, "Simple feed-forward network"),
    "wavenet": ("WaveNet", {}, "WaveNet (neural network)"),
    "toto2_small": ("Toto2", {"model_path": "Toto-2.0-22m"}, "Toto 2 small (Datadog, zero-shot)"),
    "toto2": ("Toto2", {"model_path": "Toto-2.0-313m"}, "Toto 2 (Datadog, zero-shot)"),
    "chronos_bolt_tiny": ("Chronos", {"model_path": "bolt_tiny"}, "Chronos-Bolt tiny (zero-shot)"),
    "chronos_bolt_small": ("Chronos", {"model_path": "bolt_small"}, "Chronos-Bolt small (zero-shot)"),
    "chronos_bolt_base": ("Chronos", {"model_path": "bolt_base"}, "Chronos-Bolt base (zero-shot)"),
    "chronos2_small": ("Chronos2", {"model_path": "autogluon/chronos-2-small"}, "Chronos-2 small (zero-shot)"),
    "chronos2": ("Chronos2", {"model_path": "autogluon/chronos-2"}, "Chronos-2 (zero-shot)"),
    "timesfm3": ("TimesFM3", {}, "TimesFM 3 (Google, zero-shot)"),
}
# Hugging Face repos of the pretrained (zero-shot) models: downloaded once, then read from the local cache
WEIGHTS = {
    "toto2_small": "Datadog/Toto-2.0-22m", "toto2": "Datadog/Toto-2.0-313m",
    "chronos_bolt_tiny": "autogluon/chronos-bolt-tiny", "chronos_bolt_small": "autogluon/chronos-bolt-small",
    "chronos_bolt_base": "autogluon/chronos-bolt-base", "chronos2_small": "autogluon/chronos-2-small",
    "chronos2": "autogluon/chronos-2", "timesfm3": "google/timesfm-3.0-pytorch",
}
# Models whose weights may not be used for every purpose (LIC-1). Never in the defaults; a run that uses one
# says so with the results. Licenses checked at the source: docs/THIRD_PARTY.md
RESTRICTED = {
    "timesfm3": "TimesFM 3's weights are licensed by Google for non-commercial, non-production use only "
                "(testing, research, learning). Don't use this model's forecasts for paid work or a live system. "
                "License: https://huggingface.co/google/timesfm-3.0-pytorch/blob/main/LICENSE",
}
METRICS = ("MASE", "MAE", "RMSE", "RMSLE", "MAPE", "WQL")
AGGREGATES = ("mean", "sum", "last")


def config_errors(p: dict) -> list:
    """Validation for the forecast section (plain English)."""
    errors = []
    f = p.get("forecast") or {}
    if not f.get("time_column"):
        errors.append("forecast.time_column is required (the column with the date or time of each row)")
    if not p.get("data", {}).get("target"):
        errors.append("data.target is required (the number you want to forecast, e.g. sales)")
    h = f.get("horizon", 14)
    if not isinstance(h, int) or isinstance(h, bool) or not 1 <= h <= 1000:
        errors.append(f"forecast.horizon must be a whole number of steps between 1 and 1000, got {h}")
    models = f.get("models")
    if not isinstance(models, list) or not models:
        errors.append(f"forecast.models must be a non-empty list. Available: {list(MODELS)}")
    else:
        bad = [m for m in models if m not in MODELS]
        if bad:
            errors.append(f"forecast.models: unknown model(s) {bad}. Available: {list(MODELS)}")
    if f.get("metric", "MASE") not in METRICS:
        errors.append(f"forecast.metric must be one of {list(METRICS)}")
    if f.get("aggregate", "mean") not in AGGREGATES:
        errors.append(f"forecast.aggregate must be one of {list(AGGREGATES)}")
    cov = f.get("covariates") or []
    if not isinstance(cov, list) or not all(isinstance(c, str) for c in cov):
        errors.append("forecast.covariates must be a list of column names, e.g. [price, holiday]")
    bw = f.get("backtest_windows", 2)
    if not isinstance(bw, int) or isinstance(bw, bool) or not 1 <= bw <= 10:
        errors.append(f"forecast.backtest_windows must be a whole number from 1 to 10, got {bw}")
    tl = f.get("time_limit")
    if tl is not None and (not isinstance(tl, (int, float)) or tl <= 0):
        errors.append(f"forecast.time_limit must be minutes > 0 or null, got {tl}")
    idc = f.get("id_column")
    ids_ = id_columns(idc) if isinstance(idc, (str, list)) else []
    both = sorted(set(ids_) & set(cov if isinstance(cov, list) else []))
    if both:
        errors.append(f"{both} can't be a series column AND a column known in advance. A series column says WHICH "
                      "series a row belongs to (store, product); a known-in-advance column is a number that changes "
                      "over time (promotions, price). Remove it from one of the two lists")
    from checks import joined_columns_static
    bad, _ = joined_roles(cov if isinstance(cov, list) else [], joined_columns_static(p.get("data", {}).get("joins")))
    if bad:
        errors.append(not_known_error(bad))
    if f.get("time_column") and (f.get("time_column") in ids_ or f.get("time_column") in (cov if isinstance(cov, list) else [])):
        errors.append("the date column can't also be a series column or a column known in advance")
    if idc is not None and not (isinstance(idc, str) or (isinstance(idc, list) and all(isinstance(c, str) for c in idc))):
        errors.append("forecast.id_column must be a column name or a list of names (e.g. [store_nbr, family])")
    target = p.get("data", {}).get("target")
    if f.get("time_column") == target or target in id_columns(idc if isinstance(idc, (str, list)) else None):
        errors.append("forecast.time_column / id_column cannot be the target column")
    return errors


NOT_KNOWN = ("{cols} {verb} from a joined file that is not marked known_in_advance, so {it} can't be a column "
             "known in advance: the exam (and every backtest) would use the real future values, which you don't "
             "have when you forecast (e.g. tomorrow's oil price). Remove {it} from forecast.covariates: {it} is then "
             "used as past-only information. Mark the join known_in_advance: true (in the form: tick 'known in "
             "advance' on the joined file) only if you really know these values ahead (holidays, planned promotions)")


def joined_roles(covs: list, joined: dict) -> tuple:
    """ML-6. joined = {column: known_in_advance} of the columns added by data.joins.
    Returns (bad, past): covariates that come from a join NOT known in advance (refused), and the other joined
    columns of such joins, which are passed to the models as past-only information."""
    bad = [c for c in covs if c in joined and not joined[c]]
    past = [c for c, known in joined.items() if not known and c not in covs]
    return bad, past


def not_known_error(bad: list) -> str:
    one = len(bad) == 1
    return NOT_KNOWN.format(cols=", ".join(f"'{c}'" for c in bad), it="it" if one else "they",
                            verb="comes" if one else "come")


def apply_model_cache_dir():
    """model_cache_dir in configuration.json -> HF_HOME, for CLI runs and scripts too (the server sets it already)."""
    try:
        import settings
        folder = settings.load()["model_cache_dir"]
    except Exception:   # a settings problem is reported by the server / settings tools, not by a forecast run
        folder = None
    if folder:
        os.environ.setdefault("HF_HOME", str(folder))


def hf_cache_dir() -> Path:
    """Where huggingface_hub keeps downloads (same rules as the library, without importing it: importing it
    fixes its offline setting for the whole process)."""
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser()
    home = os.environ.get("HF_HOME") or Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "huggingface"
    return Path(home).expanduser() / "hub"


def hf_cached(repo: str) -> bool:
    folder = hf_cache_dir() / f"models--{repo.replace('/', '--')}"
    ref = folder / "refs/main"
    snap = folder / "snapshots" / ref.read_text().strip() if ref.exists() else None
    return bool(snap and snap.is_dir() and any(snap.iterdir()))


def license_notes(model_ids: list) -> list:
    return [RESTRICTED[m] for m in dict.fromkeys(model_ids) if m in RESTRICTED]


def weights_needed(model_ids: list) -> list:
    return list(dict.fromkeys(WEIGHTS[m] for m in model_ids if m in WEIGHTS))


def use_cached_weights(model_ids: list) -> list:
    """PRIV-1: when every pretrained model this run needs is already downloaded, switch the Hugging Face
    libraries to offline mode, so the run makes no network calls at all. Returns the repos still missing
    (those are downloaded once, from huggingface.co). Must run before AutoGluon is imported."""
    apply_model_cache_dir()
    missing = [r for r in weights_needed(model_ids) if not hf_cached(r)]
    if not missing:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    return missing


def _ag(p: dict = None):
    """Imports AutoGluon. p: the run's settings, so the stage can go offline first (stages pass it on first use)."""
    missing = use_cached_weights(list(p["forecast"].get("models") or [])) if p else []
    if missing:
        print(f"Downloading model weights once from huggingface.co: {missing}. Later runs use the saved copy and "
              "need no internet. To download ahead of time: python scripts/download_models.py", flush=True)
    try:
        import autogluon.timeseries as ag
        return ag
    except ImportError:
        fail("forecasting needs the optional time-series libraries. Install them with:  "
             "uv sync --extra timeseries   (or: pip install 'autogluon.timeseries>=1.6' 'timesfm[torch]>=3.0')")


def to_tsdf(df: pd.DataFrame, freq: str = None):
    ag = _ag()
    d = df.copy()
    d[TS] = pd.to_datetime(d[TS])
    t = ag.TimeSeriesDataFrame.from_data_frame(d, id_column=ID, timestamp_column=TS)
    return t.convert_frequency(freq) if freq else t


def _cols(p):
    f = p.get("forecast") or {}
    return p["data"]["target"], f["time_column"], f.get("id_column"), list(f.get("covariates") or [])


def id_columns(id_col) -> list:
    """forecast.id_column may be one column or a list (e.g. [store_nbr, family]: one series per pair)."""
    return [] if not id_col else [id_col] if isinstance(id_col, str) else list(id_col)


def prepare(df: pd.DataFrame, p: dict, notes: list, past: list = None) -> pd.DataFrame:
    """Raw table -> long format (item_id, timestamp, target, covariates, past-only columns), one row per series per
    time. past: number columns known only up to now (joined, not known in advance, ML-6); text ones are skipped."""
    target, time_col, id_col, covs = _cols(p)
    f = p.get("forecast") or {}
    ids = id_columns(id_col)
    need = [target, time_col] + ids + covs
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"column(s) {missing} not found. Columns are: {list(df.columns)}")
    series = df[ids].astype(str).agg(" | ".join, axis=1) if ids else SINGLE
    out = pd.DataFrame({ID: series, TS: read_dates(df[time_col], time_col, dayfirst=bool(p["data"].get("dayfirst")))})
    if pd.api.types.is_numeric_dtype(out[TS]):
        raise ValueError(f"forecast.time_column '{time_col}' must contain dates (e.g. 2024-03-01), not plain numbers")
    out[target] = pd.to_numeric(df[target], errors="coerce")
    for c in covs:
        out[c] = pd.to_numeric(df[c], errors="coerce")
        if out[c].isna().all():
            raise ValueError(f"covariate '{c}' must be a number column (e.g. price, 0/1 for holiday)")
    text = []
    for c in past or []:
        v = pd.to_numeric(df[c], errors="coerce") if c in df.columns else None
        if v is None or v.notna().sum() < 0.5 * df[c].notna().sum() or v.isna().all():
            text.append(c)
        else:
            out[c] = v
    if text:
        notes.append(f"joined column(s) {text} are not numbers, so forecasts can't use them")
    covs = covs + [c for c in past or [] if c not in text]   # filled the same way below
    bad = int(out[TS].isna().sum())
    if bad:
        notes.append(f"removed {bad} rows whose '{time_col}' could not be read as a date")
        out = out[out[TS].notna()]
    dups = int(out.duplicated([ID, TS]).sum())
    if dups:
        how = f.get("aggregate", "mean")
        notes.append(f"{dups} rows share a series and time step with another row; combined them by '{how}' "
                     "(forecast.aggregate)")
        out = out.groupby([ID, TS], as_index=False).agg(how)
    out = out.sort_values([ID, TS]).reset_index(drop=True)
    for c in covs:   # gaps in a known-in-advance column: the last known value of that series (never a later one:
        if out[c].isna().any():   # that would copy exam-period values into training rows, EXAM-2d)
            out[c] = out.groupby(ID)[c].ffill()
            lead = int(out[c].isna().sum())
            if lead:
                notes.append(f"'{c}': {lead} empty value(s) before its first known value were set to 0")
                out[c] = out[c].fillna(0)
    return out


def _period(test) -> str:
    """'2017-07-31 to 2017-08-15', or the range of starts when series end on different dates."""
    t = test.reset_index().groupby(ID)[TS]
    first, last = t.min(), t.max()
    if first.nunique() == 1:
        return f"{first.iloc[0].date()} to {last.iloc[0].date()}"
    return f"starting between {first.min().date()} and {first.max().date()}, depending on the series"


def hyperparameters_note(model_ids: list) -> list:
    dup = [m for m in model_ids if m == "auto_ets"] if "ets" in model_ids else []
    return ["auto_ets is the same model as ets in this AutoGluon version; it is raced once"] if dup else []


def _step(freq: str):
    """Rough length of one step of a pandas frequency, for comparing frequencies (None if unknown)."""
    try:
        return pd.Timedelta(pd.tseries.frequencies.to_offset(freq))
    except (ValueError, TypeError):
        # week (with a weekday) / working day / month / quarter / year offsets have no fixed length
        rough = {"W": 7, "B": 1, "M": 30, "Q": 91, "Y": 365, "A": 365}
        for k, days in rough.items():
            if str(freq).upper().startswith(k):
                return pd.Timedelta(days=days)
        return None


def guess_freq(long: pd.DataFrame):
    """The most common step between consecutive dates of the same series, as a pandas frequency, or None."""
    t = long[[ID, TS]].drop_duplicates()
    gaps = t.groupby(ID)[TS].diff().dropna()
    if gaps.empty:
        return None
    step = gaps.mode().iloc[0]
    days = step / pd.Timedelta(days=1)
    if step < pd.Timedelta(days=1):
        minutes = int(round(step / pd.Timedelta(minutes=1)))
        return "h" if minutes == 60 else f"{minutes}min" if minutes >= 1 else None
    if days == 1:
        return "D"
    if days == 7:
        return f"W-{t[TS].iloc[0].day_name()[:3].upper()}"   # weeks ending on the data's weekday
    if 28 <= days <= 31:
        return "MS" if (t[TS].dt.day == 1).mean() > 0.9 else "ME"
    if 89 <= days <= 92:
        return "QS" if (t[TS].dt.day == 1).mean() > 0.9 else "QE"
    if 365 <= days <= 366:
        return "YS" if (t[TS].dt.day == 1).mean() > 0.9 else "YE"
    return f"{int(days)}D" if days == int(days) else None


# =====================================================================
# Stage 1: ingest
# =====================================================================
def ingest(p: dict):
    target, time_col, id_col, covs = _cols(p)
    f = p["forecast"]
    h = int(f.get("horizon", 14))
    progress(2, "Reading the time series")
    df = pd.read_csv(ROOT / p["data"]["raw_path"])
    print(f"Loaded {df.shape[0]} rows x {df.shape[1]} columns from {p['data']['raw_path']}")
    notes, warnings = [], []
    joined = {}   # column -> known in advance? (data.joins)
    try:
        if p["data"].get("joins"):
            df = apply_joins(df, p["data"]["joins"], base_dir=ROOT, notes=notes, dayfirst=bool(p["data"].get("dayfirst")),
                             added=joined)
        bad, past = joined_roles(covs, joined)
        if bad:   # ML-6: never feed real future values of e.g. oil prices into the exam
            raise ValueError(not_known_error(bad))
        past = [c for c in past if c not in (target, time_col, *id_columns(id_col))]
        rows_before = len(df)
        long = prepare(df, p, notes, past=past)
        past = [c for c in past if c in long.columns]
        if past:
            notes.append(f"joined column(s) {past} are used as past-only information (not known in advance)")
    except ValueError as e:
        fail(str(e))
    merged = rows_before - len(long)
    if merged > 0.2 * rows_before:
        warnings.append(f"{merged / rows_before:.0%} of the rows were combined because they share a series and a date. "
                        "That usually means the series columns are wrong: they must say WHICH series a row belongs to "
                        f"(e.g. store + product). Now: {id_columns(id_col) or 'none (one series)'}. Check forecast.id_column")
    tsdf = to_tsdf(long)
    freq = f.get("freq") or tsdf.infer_frequency()
    if not freq or freq == "IRREG":
        freq = guess_freq(long)   # a few missing dates (e.g. closed on Christmas) make the exact check fail
        if freq:
            notes.append(f"dates are not perfectly regular (some time steps are missing); using the most common "
                         f"step, '{freq}'. Set forecast.freq to choose another")
    if not freq:
        fail(f"could not work out how often '{time_col}' repeats (daily, weekly, monthly ...). "
             "Set forecast.freq, e.g. D (daily), W (weekly), MS (monthly), h (hourly)")
    if f.get("freq"):
        # a chosen frequency finer than the dates (e.g. "every hour" for daily data) fills the series with
        # empty steps (23 of 24 for daily data) and no model can be scored: stop and say so, before training
        natural = guess_freq(long)
        if natural and _step(freq) and _step(natural) and _step(freq) < _step(natural) * 0.9:
            fail(f"'How often is there a value?' is set to '{freq}', but your dates are about one per '{natural}'. "
                 f"That would make most time steps empty. Set forecast.freq to {natural}, or leave it empty to detect it")
    before = len(tsdf)
    tsdf = tsdf.convert_frequency(freq)
    gaps = int(tsdf[target].isna().sum())
    if len(tsdf) > before or gaps:
        notes.append(f"{gaps} missing time steps or empty values; the models fill them from neighbouring values")
    if gaps > 0.3 * len(tsdf):
        warnings.append(f"{gaps / len(tsdf):.0%} of all time steps are empty and had to be filled in. Forecasts from "
                        "mostly made-up values are unreliable: check the series columns and the date column")
    # every series needs history for the backtests AND the exam
    lengths = tsdf.num_timesteps_per_item()
    need = h * (int(f.get("backtest_windows", 2)) + 2)
    short = lengths[lengths < need].index.tolist()
    if short:
        notes.append(f"{len(short)} series have fewer than {need} time steps (horizon x (backtests + 2)) "
                     f"and were left out, e.g. {short[:3]}")
        tsdf = tsdf[~tsdf.index.get_level_values(ID).isin(short)]
    if tsdf.num_items == 0:
        fail(f"no series is long enough: each needs at least {need} time steps for a horizon of {h}. "
             "Lower forecast.horizon or forecast.backtest_windows")
    train, full = tsdf.slice_by_timestep(None, -h), tsdf
    test = full.groupby(level=ID, sort=False).tail(h)
    ends = tsdf.reset_index().groupby(ID)[TS].max()
    early = ends[ends < ends.max() - pd.tseries.frequencies.to_offset(freq) * h]
    if len(early):
        warnings.append(f"{len(early)} of {len(ends)} series stop before the latest date ({ends.max().date()}), as early "
                        f"as {early.min().date()}. Each series is tested on its own last {h} steps, so their exam lies "
                        "in the past. Check that the series columns are right, or remove series that ended")
    out = ROOT / "data/processed"
    out.mkdir(parents=True, exist_ok=True)
    train.reset_index().to_csv(out / "train.csv", index=False)
    test.reset_index().to_csv(out / "test.csv", index=False)
    t = train.index.get_level_values(TS)
    checks = {"task": "forecast", "split": "time", "freq": freq, "horizon": h, "series": int(tsdf.num_items),
              "past_covariates": past,
              "rows": int(len(tsdf)), "train_end": str(t.max()), "split_notes": notes + [
                  f"{tsdf.num_items} series, one value per '{freq}'. The last {h} steps of every series "
                  f"({_period(test)}) are the exam; everything before is for training"],
              "warnings": warnings,
              "leakage": [], "suspicious_columns": [], "dropped_columns": []}
    json.dump(checks, open(out / "checks.json", "w"), indent=2, default=str)
    for n in checks["split_notes"]:
        print(f"  note: {n}")
    for w in warnings:
        print(f"  WARNING: {w}")
    progress(6, f"Split done: {tsdf.num_items} series, last {h} steps held out")


# =====================================================================
# Stage 2: train
# =====================================================================
def hyperparameters(model_ids: list) -> dict:
    hp, seen = {}, set()
    for m in model_ids:
        key, params, _ = MODELS[m]
        if (key, json.dumps(params, sort_keys=True)) in seen:   # e.g. ets + auto_ets: the same model twice
            continue
        seen.add((key, json.dumps(params, sort_keys=True)))
        if key == "TimesFM3":
            from forecast_models import TimesFM3Model
            key = TimesFM3Model
        hp.setdefault(key, []).append(dict(params))
    return hp


def friendly(ag_name: str) -> str:
    """AutoGluon model name -> plain name, e.g. Chronos[bolt_small] -> Chronos-Bolt small (zero-shot)."""
    base = ag_name.split("[")[0].removesuffix("Model")
    base = {"Croston": "CrostonSBA"}.get(base, base)   # AutoGluon's short name for it
    same = [(params, label) for key, params, label in MODELS.values() if key == base]
    for params, label in same:   # several sizes of one model: match the checkpoint in the name
        path = str(params.get("model_path", "")).replace("/", "__")
        if path and path in ag_name:
            return label
    if same:
        return same[0][1]
    return "Weighted team of the best models" if ag_name.startswith("WeightedEnsemble") else ag_name


def train(p: dict):
    t0 = time.time()
    ag = _ag(p)
    target, time_col, id_col, covs = _cols(p)
    f = p["forecast"]
    metric = f.get("metric", "MASE")
    checks = json.load(open(ROOT / "data/processed/checks.json"))
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    summary = {"task": "forecast", "target": target, "sort_metric": metric, "stages": {}, "notes": [],
               "warnings": list(checks.get("warnings") or []), "data_checks": checks, "train_rows": None}
    train_df = to_tsdf(pd.read_csv(ROOT / "data/processed/train.csv"), checks["freq"])
    summary["train_rows"] = int(len(train_df))
    models = list(f["models"])
    summary["notes"] += hyperparameters_note(models)   # e.g. ets + auto_ets: the same model, raced once
    for note in license_notes(models):                  # LIC-1: training-side information, visible while locked
        summary["warnings"].append(note)
        print(f"  LICENSE: {note}", flush=True)
    progress(10, f"Racing {len(models)} forecasting models on backtests")
    print(f"\n=== FORECAST: {len(models)} models, horizon {checks['horizon']}, {train_df.num_items} series ===",
          flush=True)
    shutil.rmtree(ROOT / "models/forecaster", ignore_errors=True)   # leftovers of an interrupted attempt
    predictor = ag.TimeSeriesPredictor(
        target=target, prediction_length=checks["horizon"], freq=checks["freq"], eval_metric=metric,
        known_covariates_names=covs or None, quantile_levels=QUANTILES,
        path=str(ROOT / "models/forecaster"), verbosity=2, log_to_file=False)
    tl = f.get("time_limit")
    predictor.fit(train_df, hyperparameters=hyperparameters(models), time_limit=int(tl * 60) if tl else None,
                  num_val_windows=int(f.get("backtest_windows", 2)), enable_ensemble=bool(f.get("ensemble", True)),
                  random_seed=p["base"].get("random_state", 42))
    progress(85, "Model race finished")
    lb = predictor.leaderboard(silent=True)
    # AutoGluon reports scores as "higher is better" (errors are negated); show the real error
    rows = [{"id": r.model, "Model": friendly(r.model), metric: round(float(-r.score_val), 4),
             "TT (Sec)": round(float(r.fit_time_marginal or 0) + float(r.pred_time_val or 0), 2)}
            for r in lb.itertuples() if pd.notna(r.score_val)]
    if not rows:
        fail(f"no model could be scored on the past periods ({metric} came out empty for every model). This usually "
             "means most values are empty: check 'How often is there a value?' (leave it on detect), the date column "
             "and the series columns. See the warnings in the ingest step above")
    board = pd.DataFrame(rows).set_index("id").sort_values(metric)
    board.to_csv(reports / "model_comparison.csv")
    print(board.to_string(), flush=True)
    best = predictor.model_best
    summary["winner"] = {"id": best, "name": friendly(best)}
    summary["final_model"] = friendly(best)
    summary["stages"]["compare"] = {metric: float(board.loc[best, metric])} if best in board.index else {}
    past = list(checks.get("past_covariates") or [])
    summary["forecast"] = {"horizon": checks["horizon"], "freq": checks["freq"], "series": checks["series"],
                           "models": models, "covariates": covs, "past_covariates": past,
                           "backtest_windows": int(f.get("backtest_windows", 2))}
    json.dump({"model": friendly(best), "params": {"autogluon_name": best}}, open(reports / "best_model.json", "w"),
              indent=2)
    schema = {"task": "forecast", "target": target, "time_column": time_col, "id_column": id_col,
              "covariates": covs, "past_covariates": past, "freq": checks["freq"], "horizon": checks["horizon"],
              "features": [],
              "threshold": None, "joins": resolved_joins(p["data"].get("joins")), "dayfirst": bool(p["data"].get("dayfirst"))}
    json.dump(schema, open(ROOT / "models/schema.json", "w"), indent=2)
    (reports / "plots").mkdir(exist_ok=True)
    summary["train_seconds"] = round(time.time() - t0, 1)
    json.dump(summary, open(reports / "summary.json", "w"), indent=2, default=str)
    print(f"\nWinner: {friendly(best)}", flush=True)


# =====================================================================
# Stage 3: evaluate
# =====================================================================
def per_series_mase(actual: dict, pred: dict, history: dict, season: int) -> float:
    """MASE as AutoGluon defines it (the score that picked the winner, ML-5): for each series, its mean absolute error
    divided by its own in-sample error of "repeat the value from one season earlier", then the average over series.
    Constant series (that error is 0) are undefined and skipped. dicts: series -> numpy array."""
    ratios = []
    for item, a in actual.items():
        h = np.asarray(history.get(item, []), float)
        if len(h) <= season:
            continue
        scale = float(np.nanmean(np.abs(h[season:] - h[:-season])))
        a, f = np.asarray(a, float), np.asarray(pred[item], float)
        ok = ~np.isnan(a) & ~np.isnan(f)
        if scale > 0 and ok.any():
            ratios.append(float(np.mean(np.abs(a[ok] - f[ok]))) / scale)
    return float(np.mean(ratios)) if ratios else float("nan")


def scores(actual: np.ndarray, pred: np.ndarray, low: np.ndarray, high: np.ndarray) -> dict:
    err = actual - pred
    nz = np.abs(actual) > 1e-9
    out = {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))),
           "coverage": float(np.mean((actual >= low) & (actual <= high)))}
    if nz.any():
        out["mape"] = float(np.mean(np.abs(err[nz] / actual[nz])))
    if (actual >= 0).all():   # the Kaggle store-sales metric; forecasts below 0 count as 0
        out["rmsle"] = float(np.sqrt(np.mean((np.log1p(np.clip(pred, 0, None)) - np.log1p(actual)) ** 2)))
    return out


def evaluate(p: dict):
    ag = _ag(p)
    target, _, _, covs = _cols(p)
    progress(90, "Final exam: forecasting the held-out steps")
    start_exam_log()
    checks = json.load(open(ROOT / "data/processed/checks.json"))
    freq, h = checks["freq"], checks["horizon"]
    train = to_tsdf(pd.read_csv(ROOT / "data/processed/train.csv"), freq)
    test = to_tsdf(pd.read_csv(ROOT / "data/processed/test.csv"), freq)
    predictor = ag.TimeSeriesPredictor.load(str(ROOT / "models/forecaster"))
    known = test[covs] if covs else None
    fc = predictor.predict(train, known_covariates=known)
    joined = fc.join(test[[target]], how="inner")
    a, m = joined[target].to_numpy(float), joined["mean"].to_numpy(float)
    lo, hi = joined[LOW].to_numpy(float), joined[HIGH].to_numpy(float)
    ok = ~np.isnan(a)
    from autogluon.timeseries.utils.datetime import get_seasonality
    season = max(1, get_seasonality(freq))
    sc = scores(a[ok], m[ok], lo[ok], hi[ok])
    # MASE per series, the same definition that picked the winner (a pooled scale gave a different number, ML-5)
    by = joined.reset_index()
    mase = per_series_mase({k: g[target].to_numpy(float) for k, g in by.groupby(ID)},
                           {k: g["mean"].to_numpy(float) for k, g in by.groupby(ID)},
                           {k: g[target].to_numpy(float) for k, g in train.reset_index().groupby(ID)}, season)
    if not np.isnan(mase):
        sc["mase"] = mase
    sc = {k: round(v, 4) for k, v in sc.items()}
    # baseline for the verdict: repeat the last season of each series
    base = []
    for item, g in train.groupby(level=ID, sort=False):
        last = g[target].to_numpy(float)[-season:]
        base.append(np.resize(last, h))
    naive = np.concatenate(base)[: len(a)]
    baseline_mae = float(np.nanmean(np.abs(a - naive))) if len(naive) == len(a) else None
    (ROOT / "reports").mkdir(exist_ok=True)
    json.dump(sc, open(ROOT / "reports/metrics.json", "w"), indent=2)
    sample = joined.reset_index()[[ID, TS, target, "mean", LOW, HIGH]]
    sample.columns = ["series", "timestamp", "actual", "predicted", "low", "high"]
    sample.head(200).to_csv(ROOT / "reports/test_predictions.csv", index=False)
    # drawn from the exam rows: kept apart, shown only after the exam is unlocked (EXAM-1)
    plot(train, test, fc, target, ROOT / "reports/exam_plots/forecast.png")
    sp = ROOT / "reports/summary.json"
    summary = json.load(open(sp)) if sp.exists() else {}
    summary.update(test_rows=int(ok.sum()), baseline_mae=None if baseline_mae is None else round(baseline_mae, 4),
                   interval=0.8)
    yt, yp = a[ok], m[ok]
    # neighbouring steps of a series are related, so single steps would give too narrow a range (ML-4):
    # re-sample whole series, or with one series, blocks of consecutive steps
    series = joined.index.get_level_values(ID).to_numpy()[ok]
    if len(set(series)) > 1:
        boot, summary["test_ci_method"] = series, "whole series"
    else:
        block = max(2, int(round(np.sqrt(len(yt)))))
        boot, summary["test_ci_method"] = np.arange(len(yt)) // block, f"blocks of {block} time steps"
    summary["test_ci"] = {
        "mae": bootstrap_ci(lambda x, y: float(np.mean(np.abs(x - y))), yt, yp, groups=boot),
        "rmse": bootstrap_ci(lambda x, y: float(np.sqrt(np.mean((x - y) ** 2))), yt, yp, groups=boot)}
    from checks import small_exam_warnings
    small = small_exam_warnings(int(ok.sum()))
    summary.update(exam_warnings=small, exam_small=bool(small))   # EXAM-3
    summary["exam_keys"] = ["baseline_mae", "test_ci", "exam_warnings", "exam_small"]   # from the exam rows (EXAM-1)
    json.dump(summary, open(sp, "w"), indent=2, default=str)
    exam_print("TEST SCORES:", sc)
    from utils import log_to_mlflow
    log_to_mlflow(p)
    progress(100, "Done")


def plot(train, test, fc, target, path, max_series: int = 4):
    """History (last part), what really happened, and the forecast with its 80% range."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    items = list(fc.index.get_level_values(ID).unique()[:max_series])
    fig, axes = plt.subplots(len(items), 1, figsize=(9, 2.6 * len(items)), squeeze=False)
    h = len(fc.loc[items[0]])
    for ax, item in zip(axes[:, 0], items):
        hist = train.loc[item][target].iloc[-3 * h:]
        f = fc.loc[item]
        ax.plot(hist.index, hist.values, color="#555", label="history")
        ax.plot(test.loc[item].index, test.loc[item][target].values, color="#111", lw=2, label="what happened")
        ax.plot(f.index, f["mean"].values, color="#3b5bdb", lw=2, label="forecast")
        ax.fill_between(f.index, f[LOW].values, f[HIGH].values, color="#3b5bdb", alpha=0.18, label="80% range")
        ax.set_title(str(item) if item != SINGLE else target, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


# =====================================================================
# predict.py: the future
# =====================================================================
def predict_future(p: dict, schema: dict, df: pd.DataFrame) -> pd.DataFrame:
    """
    df = history in the same layout as the training file. For forecast.covariates, add rows AFTER the last
    date with an empty target and the known future values (e.g. planned price). Returns one row per series
    per future step: series, timestamp, prediction, low (10%), high (90%).
    """
    ag = _ag(p)
    target, covs, freq, h = schema["target"], schema["covariates"], schema["freq"], schema["horizon"]
    notes = []
    if schema.get("joins"):
        df = apply_joins(df, schema["joins"], notes=notes, dayfirst=bool(schema.get("dayfirst")))
    long = prepare(df, p, notes, past=schema.get("past_covariates") or [])
    future = long[long[target].isna()]
    hist = long[long[target].notna()]
    if hist.empty:
        raise ValueError(f"the file has no rows with a value in '{target}', so there is no history to forecast from")
    history = to_tsdf(hist, freq)
    known = None
    if covs:
        if future.empty:
            raise ValueError(f"this model uses {covs}, known in advance. Add {h} rows per series after the last "
                             f"date, with '{target}' empty and the planned values of {covs}")
        known = to_tsdf(future, freq)[covs]
        expected = len(history.index.get_level_values(ID).unique()) * h
        if len(known) < expected:
            raise ValueError(f"need {h} future rows per series with {covs} filled in, found {len(known)} in total")
    predictor = ag.TimeSeriesPredictor.load(str(ROOT / "models/forecaster"))
    fc = predictor.predict(history, known_covariates=known).reset_index()
    out = fc[[ID, TS, "mean", LOW, HIGH]]
    out.columns = ["series", "timestamp", "prediction", "low", "high"]
    return out, notes
