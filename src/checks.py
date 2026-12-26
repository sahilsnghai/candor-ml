"""
Safety checks shared by the pipeline stages, the API and the tests.

Nothing in here imports PyCaret, so it is fast to import and easy to test.

- split_data()           random / group / time train-test split
- leakage_report()       flags columns that predict the target suspiciously well on their own
- best_threshold()       picks the yes/no cut-off for two-class problems
- sample_rows()          smaller random sample for a quick first look
- find_free_text()       spots long free-text columns (comments, descriptions)
- feature_schema()       records the columns, types and normal values a model was trained on
- check_columns()        compares new data to that schema before predicting
- drift_report()         warns when new data looks very different from the training data
- unusual_rows()         which rows have values the model never saw (per-row drift flag)
- id_columns()           columns that identify a row (customer_id, codes): not model inputs
- bootstrap_ci()         confidence range for a test score
- data_quality()         plain-English data report after upload (duplicates, gaps, outliers, ...)
- group_report()         test scores per group of a sensitive column (fairness)
- apply_joins()          adds columns from other files (holidays, prices, store details) by matching key columns
"""
import warnings

import re

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.model_selection import GroupShuffleSplit, train_test_split

SPLIT_METHODS = ("random", "group", "time")
LEAKAGE_ACTIONS = ("warn", "drop", "off")
THRESHOLD_METRICS = ("auto", "F1", "F2", "F0.5", "MCC", "Kappa", "Accuracy", "Balanced Accuracy")
FREE_TEXT_ACTIONS = ("drop", "use", "keep")


# =====================================================================
# Quick look on a sample
# =====================================================================
def sample_rows(df: pd.DataFrame, n: int, target: str, task: str, group_column: str = None,
                seed: int = 42):
    """Returns (sampled_df, note). Keeps whole groups together and, for classification,
    the same share of each class (so a rare class doesn't disappear from the sample)."""
    if not n or len(df) <= n:
        return df, None
    if group_column and group_column in df.columns:
        groups = df[group_column].astype(str)
        sizes = groups.value_counts().sample(frac=1, random_state=seed)
        keep = sizes.index[sizes.cumsum() <= n]
        if len(keep) < 2:
            keep = sizes.index[:2]
        out = df[groups.isin(keep)]
    elif task == "classification":
        frac = n / len(df)
        out = df.groupby(target, group_keys=False).apply(
            lambda g: g.sample(max(1, int(round(len(g) * frac))), random_state=seed))
    else:
        out = df.sample(n, random_state=seed)
    out = out.sort_index()   # keep the original row order (matters for the time split)
    return out, (f"quick look: used a random sample of {len(out):,} of {len(df):,} rows (data.sample_rows). "
                 "Scores are a rough guide; remove sample_rows for the full run.")


# =====================================================================
# Free text
# =====================================================================
def find_free_text(df: pd.DataFrame, columns=None, min_length: int = 30, min_words: int = 5,
                   min_unique_share: float = 0.3) -> list:
    """Text columns that look like sentences (comments, complaints, descriptions), not categories.
    Treated as categories they turn into thousands of one-off values the model can't learn from.
    Returns [{column, avg_length, avg_words, unique_share}]."""
    out = []
    for c in columns or df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            continue
        s = s.dropna().astype(str)
        if len(s) < 20:
            continue
        avg_len = float(s.str.len().mean())
        avg_words = float(s.str.split().str.len().mean())
        uniq = s.nunique() / len(s)
        if avg_len >= min_length and avg_words >= min_words and uniq >= min_unique_share:
            out.append({"column": str(c), "avg_length": round(avg_len, 1),
                        "avg_words": round(avg_words, 1), "unique_share": round(float(uniq), 3)})
    return out


# =====================================================================
# Train / test split
# =====================================================================
MAX_BAD_DATES = 0.05   # more unreadable dates than this stops the run (DATA-1)


def parse_time(s: pd.Series, dayfirst: bool = False) -> pd.Series:
    """Numbers (years, epoch seconds) are used as they are; anything else is parsed as a date. Unreadable values
    become NaT. Several formats in one column are fine (2024-01-08, 01/09/2024, Jan 10 2024): pandas guesses ONE
    format from the first value, so values that don't fit it are read again one by one (DATA-1). Doing that only
    for the misfits keeps big files fast. dayfirst: 03/04/2024 = 3 April instead of 4 March."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out = pd.to_datetime(s, errors="coerce", dayfirst=dayfirst)
        retry = out.isna() & s.notna() & (s.astype(str).str.strip() != "")
        if retry.any():
            out = out.copy()
            out[retry] = pd.to_datetime(s[retry].astype(str), errors="coerce", format="mixed", dayfirst=dayfirst)
    return out


def read_dates(s: pd.Series, column: str, dayfirst: bool = False, max_bad: float = MAX_BAD_DATES) -> pd.Series:
    """parse_time, but stops with a plain message when more than max_bad of the non-empty values can't be read:
    quietly dropping them could throw away most of the data."""
    t = parse_time(s, dayfirst=dayfirst)
    filled = s.notna() & (s.astype(str).str.strip() != "")
    bad = filled & t.isna()
    n_bad, n = int(bad.sum()), int(filled.sum())
    if n and n_bad / n > max_bad:
        examples = list(s[bad].astype(str).unique()[:3])
        raise ValueError(f"'{column}': {n_bad} of {n} values ({n_bad / n:.0%}) could not be read as dates, "
                         f"e.g. {examples}. Fix them in the file (or empty them). If your dates are written day "
                         "first (31/12/2024), set data.dayfirst: true")
    return t


def split_data(df: pd.DataFrame, target: str, task: str, method: str = "random",
               test_size: float = 0.2, random_state: int = 42, stratify: bool = True,
               group_column: str = None, time_column: str = None, dayfirst: bool = False):
    """
    Returns (train, test, notes).

    random: shuffled split (stratified for classification when possible)
    group:  every value of group_column lands entirely in train OR test, never both
            (e.g. all rows of one customer), so the test score is not inflated
    time:   oldest rows train, newest rows test, so the model never learns from the future
    """
    notes = []
    if method == "group":
        if group_column not in df.columns:
            raise ValueError(f"data.group_column '{group_column}' not found")
        groups = df[group_column].astype("object")
        if groups.isna().any():
            notes.append(f"{int(groups.isna().sum())} rows have an empty '{group_column}'; "
                         "each is treated as its own group")
            filler = pd.Series([f"__row_{i}" for i in range(len(df))], index=df.index)
            groups = groups.fillna(filler)
        groups = groups.astype(str)   # mixed numbers/text can't be sorted
        if groups.nunique() < 2:
            raise ValueError(f"data.group_column '{group_column}' needs at least 2 different values")
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        tr, te = next(gss.split(df, groups=groups))
        train, test = df.iloc[tr], df.iloc[te]
        notes.append(f"group split on '{group_column}': {groups.iloc[tr].nunique()} groups in train, "
                     f"{groups.iloc[te].nunique()} in test, none shared")
        return train, test, notes

    if method == "time":
        if time_column not in df.columns:
            raise ValueError(f"data.time_column '{time_column}' not found")
        t = read_dates(df[time_column], time_column, dayfirst=dayfirst)
        bad = int(t.isna().sum())
        if bad == len(df):
            raise ValueError(f"data.time_column '{time_column}' could not be read as dates or numbers")
        if bad:
            notes.append(f"removed {bad} rows whose '{time_column}' could not be read as a date")
            df, t = df[t.notna()], t[t.notna()]
        order = np.argsort(t.values, kind="stable")
        df, t = df.iloc[order], t.iloc[order]
        if t.nunique() < 2:
            raise ValueError(f"data.time_column '{time_column}' needs at least 2 different dates to split by time")
        # cut BETWEEN two dates, never inside one (DATA-3): every row of the cut date goes to the test part,
        # so "train is everything before X" is true; if that would leave no training rows, cut one date later
        n_test = max(1, int(round(len(df) * test_size)))
        cut = t.iloc[-n_test]
        if (t < cut).sum() == 0:
            cut = t[t > cut].min()
        is_test = (t >= cut).values
        train, test = df[~is_test], df[is_test]
        notes.append(f"time split on '{time_column}': train is everything before {cut}, test is from {cut} on")
        share = len(test) / len(df)
        if abs(share - test_size) >= 0.01:
            notes.append(f"test share is {share:.0%} instead of {test_size:.0%}: rows with the same date are kept "
                         "together (all in train or all in test)")
        return train, test, notes

    strat = None
    if task == "classification" and stratify:
        if df[target].value_counts().min() >= 2:
            strat = df[target]
        else:
            notes.append("a class has <2 rows, stratify turned off")
    train, test = train_test_split(df, test_size=test_size, random_state=random_state, stratify=strat)
    return train, test, notes


# =====================================================================
# Data problems the settings check can't see (VAL-1)
# =====================================================================
def data_errors(df: pd.DataFrame, target: str, task: str, group_column: str = None, folds: int = 5,
                test_size: float = 0.2) -> list:
    """Problems with THIS file for these settings, found before training (each says what to change).
    Checked by the API before a job starts and by ingest (CLI)."""
    errors = []
    if target in df.columns:
        y = df[target].dropna()
        y = y[y.astype(str).str.strip() != ""]
        if y.empty:
            errors.append(f"'{target}' is empty in every row, so there is nothing to learn. "
                          "Choose the column you want to predict, or fill it in the file.")
        elif task == "classification" and y.nunique() < 2:
            errors.append(f"'{target}' has only one answer ({str(y.iloc[0])!r}) in every row. A model needs at "
                          "least two different answers to learn from: check the file, or pick another column.")
    if group_column and group_column in df.columns:
        n = int(df[group_column].nunique(dropna=False))
        train_groups = n - max(1, int(np.ceil(test_size * n)))
        if train_groups < folds:
            errors.append(f"'{group_column}' has only {n} different values (groups). With a group split about "
                          f"{max(train_groups, 0)} of them stay for training, but cross-validation needs at least "
                          f"{folds} (compare.fold). Lower compare.fold to {max(2, train_groups)}, use a column with "
                          "more groups, or use split: random.")
    return errors


def no_model_message(failures: dict) -> str:
    """What to say when every model failed (instead of 'Check the log above'): the cause, in plain words."""
    first_model, first = next(iter(failures.items()), ("", "no model was tried"))
    text = " ".join(failures.values()).lower()
    if "nan" in text or "missing" in text:
        why = ("A column still has empty values that the models can't handle. Keep preprocess.imputation_type "
               "on simple (it fills empty cells), or remove the column.")
    elif "could not convert string" in text or "dtype" in text:
        why = "A column has text where numbers are expected. Check the column types in the data report."
    elif "n_splits" in text or "fold" in text or "members" in text:
        why = "There are too few rows (or groups) of some answer for the number of folds. Lower compare.fold."
    elif "memory" in text:
        why = "The computer ran out of memory. Try data.sample_rows or fewer / smaller models."
    else:
        why = "See the first error below; the technical log has the details."
    return (f"None of the chosen models {list(failures)} could be trained. {why} "
            f"First error ({first_model}): {first}")


# =====================================================================
# Leakage
# =====================================================================
def _encode_for_leakage(s: pd.Series, bins: int = 20) -> pd.Series:
    """Turns any column into a small set of buckets: quantile bins for numbers, values for text."""
    if pd.api.types.is_numeric_dtype(s) and s.nunique(dropna=True) > bins:
        b = pd.qcut(s, q=bins, duplicates="drop").astype(str)
    else:
        b = s.astype(str)
    return b.where(s.notna(), "__missing__")


def _oof_bucket_scores(buckets: pd.Series, y: pd.DataFrame, folds: int, seed: int) -> np.ndarray:
    """Out-of-fold average of y per bucket. Buckets not seen in the other folds get the overall mean,
    so a unique-per-row ID column scores like a coin flip instead of looking perfect."""
    rng = np.random.RandomState(seed)
    fold_of = rng.randint(0, folds, len(buckets))
    out = np.zeros(y.shape, dtype=float)
    for k in range(folds):
        tr, va = fold_of != k, fold_of == k
        if not va.any() or not tr.any():
            continue
        means = y[tr].groupby(buckets[tr].values).mean()
        prior = y[tr].mean()
        est = means.reindex(buckets[va].values)
        out[va] = est.fillna(prior).values
    return out


def leakage_report(df: pd.DataFrame, target: str, task: str, columns=None, threshold: float = 0.98,
                   max_rows: int = 50000, seed: int = 42) -> list:
    """
    Scores how well each column predicts the target ON ITS OWN (out-of-fold, so it can't cheat).
      two-class:   AUC (0.5 = useless, 1.0 = perfect)
      multi-class: one-vs-rest AUC
      regression:  R² (0 = useless, 1.0 = perfect)
    Returns a list sorted best-first: {column, score, metric, suspicious}.
    One column scoring ~1.0 alone almost always means it was recorded after the outcome.
    """
    columns = [c for c in (columns or df.columns) if c != target]
    data = df[columns + [target]].dropna(subset=[target])
    if len(data) > max_rows:
        if task == "classification":
            # per class, so a rare class keeps enough rows for a stable score (AUC ignores class balance)
            per = max_rows // max(data[target].nunique(), 1)
            data = data.groupby(target, group_keys=False).apply(
                lambda g: g.sample(min(len(g), per), random_state=seed))
        else:
            data = data.sample(max_rows, random_state=seed)
    if len(data) < 30:
        return []
    y_raw = data[target]
    if task == "classification":
        classes = sorted(y_raw.unique(), key=str)
        if len(classes) < 2:
            return []
        y = pd.get_dummies(y_raw.astype(str)).astype(float)
        y.index = range(len(y))
    else:
        y = pd.DataFrame({"y": pd.to_numeric(y_raw, errors="coerce").values})
        if y["y"].isna().any():
            return []
    data = data.reset_index(drop=True)

    out = []
    for c in columns:
        if data[c].nunique(dropna=False) < 2:
            continue
        pred = _oof_bucket_scores(_encode_for_leakage(data[c]), y, folds=5, seed=seed)
        numeric = pd.api.types.is_numeric_dtype(data[c])
        raw = data[c].fillna(data[c].median()).values if numeric else None
        try:
            if task == "classification" and y.shape[1] == 2:
                pos = sorted(y.columns)[-1]
                score, name = metrics.roc_auc_score(y[pos], pred[:, list(y.columns).index(pos)]), "AUC"
                if numeric:   # the raw number as a ranking (catches "0 for no, >0 for yes" exactly)
                    a = metrics.roc_auc_score(y[pos], raw)
                    score = max(score, a, 1 - a)
            elif task == "classification":
                p = pred / np.clip(pred.sum(axis=1, keepdims=True), 1e-12, None)
                score = metrics.roc_auc_score(y.values.argmax(axis=1), p, multi_class="ovr",
                                              labels=list(range(y.shape[1])))
                name = "AUC"
            else:
                score, name = metrics.r2_score(y["y"], pred[:, 0]), "R2"
                if numeric and np.std(raw) > 0:   # straight-line fit on the raw number
                    score = max(score, float(np.corrcoef(raw, y["y"])[0, 1]) ** 2)
        except ValueError:
            continue
        out.append({"column": c, "score": round(float(score), 4), "metric": name,
                    "suspicious": bool(score >= threshold)})
    out.sort(key=lambda r: r["score"], reverse=True)
    return out


# =====================================================================
# Yes/no cut-off
# =====================================================================
def _score_at(metric: str, y: np.ndarray, pred: np.ndarray) -> float:
    if metric == "F1":
        return metrics.f1_score(y, pred, zero_division=0)
    if metric == "F2":
        return metrics.fbeta_score(y, pred, beta=2, zero_division=0)
    if metric == "F0.5":
        return metrics.fbeta_score(y, pred, beta=0.5, zero_division=0)
    if metric == "MCC":
        return metrics.matthews_corrcoef(y, pred)
    if metric == "Kappa":
        return metrics.cohen_kappa_score(y, pred)
    if metric == "Accuracy":
        return metrics.accuracy_score(y, pred)
    if metric == "Balanced Accuracy":
        return metrics.balanced_accuracy_score(y, pred)
    raise ValueError(f"unknown threshold metric '{metric}'")


def _scores_on_grid(metric: str, y: np.ndarray, p: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """The score of every cut-off in `grid` at once (same numbers as _score_at, cut-off by cut-off), from the
    confusion counts. Fast enough to repeat the whole search hundreds of times (ML-3)."""
    y = np.asarray(y).astype(int)
    order = np.sort(np.asarray(p, dtype=float))
    pos_sorted = np.sort(np.asarray(p, dtype=float)[y == 1])
    n, P = len(y), int(y.sum())
    N = n - P
    # predicted yes = p >= t
    pred_yes = n - np.searchsorted(order, grid, side="left")
    tp = P - np.searchsorted(pos_sorted, grid, side="left")
    fp = pred_yes - tp
    fn, tn = P - tp, N - fp
    tp, fp, fn, tn = (x.astype(float) for x in (tp, fp, fn, tn))
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec = np.where(P > 0, tp / max(P, 1), 0.0)

        def fbeta(b):
            d = b * b * prec + rec
            return np.where(d > 0, (1 + b * b) * prec * rec / np.where(d > 0, d, 1), 0.0)
        if metric == "F1":
            return fbeta(1.0)
        if metric == "F2":
            return fbeta(2.0)
        if metric == "F0.5":
            return fbeta(0.5)
        if metric == "Accuracy":
            return (tp + tn) / n
        if metric == "Balanced Accuracy":
            spec = np.where(N > 0, tn / max(N, 1), 0.0)
            return (rec + spec) / 2 if N and P else np.where(P, rec, spec)
        if metric == "MCC":
            den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            return np.where(den > 0, (tp * tn - fp * fn) / np.where(den > 0, den, 1), 0.0)
        if metric == "Kappa":
            po = (tp + tn) / n
            pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
            return np.where(pe < 1, (po - pe) / np.where(pe < 1, 1 - pe, 1), 0.0)
    raise ValueError(f"unknown threshold metric '{metric}'")


def resolve_threshold_metric(metric: str, sort_metric: str) -> str:
    """'auto' follows the score that picks the winner:
    Recall (missing a case is worse) -> F2, Precision (false alarms are worse) -> F0.5,
    MCC/Kappa/Accuracy -> the same, everything else -> F1."""
    if metric and metric != "auto":
        return metric
    return {"Recall": "F2", "Prec.": "F0.5", "MCC": "MCC", "Kappa": "Kappa",
            "Accuracy": "Accuracy"}.get(sort_metric, "F1")


def best_threshold(y_true, proba, metric: str = "F1", grid=None, tolerance: float = 0.01) -> dict:
    """
    y_true: 0/1 (1 = positive class), proba: predicted chance of the positive class.
    Returns {threshold, score, default_score, metric, precision, recall, good_range}.
    Ties go to the cut-off closest to 0.5, so we only move away from 0.5 when it really helps.
    good_range: the cut-offs around the best one that score within `tolerance` of it. A wide range
    means the exact value matters little; a narrow one far from 0.5 is worth double-checking.
    """
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba, dtype=float)
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2) if grid is None else np.asarray(grid)
    scores = _scores_on_grid(metric, y, p, grid)
    best = scores.max()
    candidates = grid[np.isclose(scores, best)]
    thr = float(candidates[np.argmin(np.abs(candidates - 0.5))])
    pred = (p >= thr).astype(int)
    # walk out from the best cut-off while the score stays close to the best
    i = int(np.where(grid == thr)[0][0])
    lo = hi = i
    while lo > 0 and scores[lo - 1] >= best - tolerance:
        lo -= 1
    while hi < len(grid) - 1 and scores[hi + 1] >= best - tolerance:
        hi += 1
    return {
        "threshold": round(thr, 2),
        "good_range": [round(float(grid[lo]), 2), round(float(grid[hi]), 2)],
        "metric": metric,
        "score": round(float(best), 4),
        "default_score": round(float(_score_at(metric, y, (p >= 0.5).astype(int))), 4),
        "precision": round(float(metrics.precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(metrics.recall_score(y, pred, zero_division=0)), 4),
    }


GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)
# Choosing a cut-off must beat 50% on held-out halves in this share of tries. Set from simulations (60 seeds,
# 500 rows): with no skill (MCC) 0.8 moves the cut-off in 6 of 60 seeds (0.9: 1), with weak real skill in 45 of 60
# (0.9: 36); credit-card fraud (0.17% positives, a large real gain) scores 0.83. Halves have half the cases,
# so a bar of 0.9 was too strict for rare answers.
MIN_GAIN_SHARE = 0.8


def crossfit_gain_share(y_true, proba, metric: str = "F1", repeats: int = 50, seed: int = 42) -> float:
    """How often does CHOOSING a cut-off pay off on rows that did not choose it? (ML-3)
    The out-of-fold rows are split in random halves (keeping the share of 'yes'); the best cut-off is chosen on one
    half and scored against 50% on the other, both ways, `repeats` times. Returns the share of wins.
    Unlike re-sampling the rows that chose the cut-off, this can't be fooled by a lucky cut-off: on data without
    a real gain it wins about half the time, not 9 in 10."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba, dtype=float)
    rng = np.random.RandomState(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    wins = tries = 0
    for _ in range(repeats):
        a = np.concatenate([rng.permutation(pos)[: len(pos) // 2], rng.permutation(neg)[: len(neg) // 2]])
        half = np.zeros(len(y), bool)
        half[a] = True
        for fit, hold in ((half, ~half), (~half, half)):
            sc = _scores_on_grid(metric, y[fit], p[fit], GRID)
            best = GRID[np.isclose(sc, sc.max())]
            t = best[np.argmin(np.abs(best - 0.5))]
            h = _scores_on_grid(metric, y[hold], p[hold], np.array([t, 0.5]))
            wins += bool(h[0] > h[1])
            tries += 1
    return round(wins / tries, 3)


def choose_cutoff(y_true, proba, metric: str = "F1", seed: int = 42) -> dict:
    """The cut-off decision on out-of-fold chances of the TRAINING rows. The best cut-off is used only when it
    beats 50% by more than 0.005, 50% is not itself near-best, and choosing a cut-off beats 50% on held-out
    halves in at least MIN_GAIN_SHARE (80%) of tries (crossfit_gain_share). Returns best_threshold()'s dict plus
    threshold (the one to use), best_found, gain_share, source."""
    res = best_threshold(y_true, proba, metric=metric)
    near_best = res["good_range"][0] <= 0.5 <= res["good_range"][1]
    use, gain_share = res["score"] > res["default_score"] + 0.005 and not near_best, None
    if use:
        gain_share = crossfit_gain_share(y_true, proba, metric, seed=seed)
        use = gain_share >= MIN_GAIN_SHARE
    source = ("optimized on training data (cross-validation, checked on held-out halves)" if use
              else "kept 50%: it scores almost as well as the best cut-off" if near_best
              else "kept 50%: moving it did not help" if gain_share is None
              else f"kept 50%: a cut-off chosen on half the rows beat 50% on the other half in only "
                   f"{gain_share:.0%} of tries (needs {MIN_GAIN_SHARE:.0%})")
    return {**res, "threshold": res["threshold"] if use else 0.5, "best_found": res["threshold"],
            "gain_share": gain_share, "source": source}


def threshold_gain_share(y_true, proba, threshold: float, metric: str = "F1", n: int = 200,
                         seed: int = 42) -> float:
    """Share of random resamples of the rows in which `threshold` beats the plain 50% cut-off.
    Kept for reference only: the same rows chose the cut-off, so this is optimistic (ML-3); train.py uses
    choose_cutoff() / crossfit_gain_share()."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba, dtype=float)
    rng = np.random.RandomState(seed)
    wins = 0
    for _ in range(n):
        idx = rng.randint(0, len(y), len(y))
        yi, pi = y[idx], p[idx]
        wins += _score_at(metric, yi, (pi >= threshold).astype(int)) > _score_at(metric, yi, (pi >= 0.5).astype(int))
    return round(wins / n, 3)


# =====================================================================
# Exam scores (classification)
# =====================================================================
def classification_scores(y_true, y_pred, pos=None) -> dict:
    """Test scores for a classifier. pos given (two answers): precision / recall / F1 of that answer.
    Otherwise (3+ answers) they are averaged over the answers WEIGHTED by how common each is, so a rare answer
    hardly counts; f1_macro gives every answer the same weight (ML-2), so a rare answer the model never
    predicts pulls it down."""
    avg = "binary" if pos is not None else "weighted"
    kw = dict(average=avg, zero_division=0, **({"pos_label": pos} if pos is not None else {}))
    out = {"accuracy": metrics.accuracy_score(y_true, y_pred),
           "precision": metrics.precision_score(y_true, y_pred, **kw),
           "recall": metrics.recall_score(y_true, y_pred, **kw),
           "f1": metrics.f1_score(y_true, y_pred, **kw),
           "f1_macro": metrics.f1_score(y_true, y_pred, average="macro", zero_division=0)}
    return {k: round(float(v), 4) for k, v in out.items()}


# =====================================================================
# Skill: does the model beat guessing? (ML-1)
# =====================================================================
LOWER_BETTER = {"MAE", "MSE", "RMSE", "RMSLE", "MAPE"}
SKILL_MARGIN = 0.02


def skill_check(task: str, winner: dict, dummy: dict, sort_metric: str) -> dict:
    """Compares the winner's cross-validation scores (training rows) with those of the dummy model: one that always
    gives the most common answer (classification) or the average (regression). A model that doesn't clearly beat
    it has learned nothing useful, however good its F1 or accuracy looks.
    Returns {beats_dummy, dummy, warning}."""
    if not dummy:
        return {"beats_dummy": True, "dummy": None, "warning": None}
    reasons = []
    if task == "classification" and winner.get("AUC") is not None and dummy.get("AUC") is not None:
        if winner["AUC"] < max(dummy["AUC"], 0.5) + SKILL_MARGIN:
            reasons.append(f"AUC {winner['AUC']:.2f} vs {max(dummy['AUC'], 0.5):.2f}")
    if task == "regression" and winner.get("R2") is not None and dummy.get("R2") is not None:
        if winner["R2"] < max(dummy["R2"], 0.0) + SKILL_MARGIN:
            reasons.append(f"R2 {winner['R2']:.3f} vs {dummy['R2']:.3f}")
    a, b = winner.get(sort_metric), dummy.get(sort_metric)
    if a is not None and b is not None and not reasons:
        worse = a > b * (1 - SKILL_MARGIN) if sort_metric in LOWER_BETTER else a < b + SKILL_MARGIN / 2
        if worse:
            reasons.append(f"{sort_metric} {a:g} vs {b:g}")
    if not reasons:
        return {"beats_dummy": True, "dummy": dummy, "warning": None}
    what = "always gives the most common answer" if task == "classification" else "always predicts the average"
    return {"beats_dummy": False, "dummy": dummy, "warning": (
        f"The best model does not clearly beat a 'model' that {what} (cross-validation on the training rows: "
        f"{'; '.join(reasons)}). Its answers are close to a guess, however good other scores look. Check that the "
        "columns can really tell the answers apart, that the target column is right, and that there are enough "
        "rows. Don't use this model for decisions." + (" The yes/no cut-off was kept at 50%."
                                                       if task == "classification" else ""))}


def exam_skill_warnings(auc_ci=None, share_flagged: float = None, actual_rate: float = None,
                        positive: str = "yes") -> list:
    """Warnings from the final exam (two-class): the AUC range includes 0.5 (could be a coin flip), or the model
    says the positive answer for almost every row (an 'everyone is yes' model can still show a fair F1)."""
    out = []
    if auc_ci and auc_ci[0] <= 0.5:
        out.append(f"The exam AUC could be as low as {auc_ci[0]:.2f} (95% range {auc_ci[0]:.2f} to {auc_ci[1]:.2f}), "
                   "which includes 0.5 = a coin flip. The exam can't show that this model is better than guessing.")
    if share_flagged is not None and share_flagged > 0.95 and (actual_rate is None or actual_rate < 0.9):
        out.append(f"The model says '{positive}' for {share_flagged:.0%} of the exam rows, while only "
                   f"{actual_rate:.0%} really are. It barely tells rows apart; precision and F1 then mostly reflect "
                   f"how common '{positive}' is.")
    return out


MIN_EXAM_ROWS, MIN_EXAM_CASES = 30, 10


def small_exam_warnings(n_rows: int, class_counts: dict = None) -> list:
    """EXAM-3: an exam this small can't be trusted (2 rows gave AUC 1.0 / F1 0.0 in the review, with no warning)."""
    out = []
    if n_rows < MIN_EXAM_ROWS:
        out.append(f"The exam has only {n_rows} rows, too small to trust: its scores (and their likely ranges) could "
                   f"be far off by luck. Use more data or a larger test_size (aim for at least {MIN_EXAM_ROWS} rows).")
    elif class_counts and len(class_counts) >= 2:
        rare, count = min(class_counts.items(), key=lambda kv: kv[1])
        if count < MIN_EXAM_CASES:
            out.append(f"The exam has only {count} '{rare}' rows, too small to trust the scores for '{rare}' "
                       f"(recall, precision, F1 could be far off by luck). Aim for at least {MIN_EXAM_CASES}: "
                       "more data or a larger test_size.")
    return out


# =====================================================================
# Column schema (checked at predict time)
# =====================================================================
MAX_CATEGORIES = 50   # text columns with more values than this are not checked for new values


def feature_schema(X: pd.DataFrame) -> list:
    """Name and type of every column, plus what its values looked like in training
    (range for numbers, the list of values for text), so new data can be compared to it."""
    out = []
    for c in X.columns:
        s = X[c]
        numeric = pd.api.types.is_numeric_dtype(s)
        col = {"name": str(c), "kind": "number" if numeric else "text",
               "missing_share": round(float(s.isna().mean()), 4)}
        v = s.dropna()
        if numeric and len(v) and not pd.api.types.is_bool_dtype(s):
            col.update(min=float(v.min()), max=float(v.max()), median=float(v.median()),
                       p01=float(v.quantile(0.01)), p99=float(v.quantile(0.99)))
        elif not numeric and len(v):
            values = v.astype(str).value_counts()
            col["n_values"] = int(len(values))
            if len(values) <= MAX_CATEGORIES:
                col["values"] = list(values.index)
        out.append(col)
    return out


def check_columns(df: pd.DataFrame, schema: list):
    """
    Returns (aligned_df, notes). Raises ValueError with a plain-English message when the data
    cannot be predicted safely (missing columns, or text where a number is expected).
    Extra columns are dropped; columns are put back in training order.
    """
    expected = [c["name"] for c in schema]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"missing column(s) the model was trained on: {missing}. "
                         f"Expected columns: {expected}")
    notes = []
    extra = [c for c in df.columns if c not in expected]
    if extra:
        notes.append(f"ignored column(s) the model does not use: {extra}")
    out = df[expected].copy()
    bad = []
    for c in schema:
        if c["kind"] != "number" or pd.api.types.is_numeric_dtype(out[c["name"]]):
            continue
        conv = pd.to_numeric(out[c["name"]], errors="coerce")
        broken = int((conv.isna() & out[c["name"]].notna()).sum())
        if broken:
            examples = out.loc[conv.isna() & out[c["name"]].notna(), c["name"]].astype(str).unique()[:3]
            bad.append(f"'{c['name']}' should be a number but has {broken} text value(s), e.g. {list(examples)}")
        else:
            out[c["name"]] = conv
    if bad:
        raise ValueError("wrong column type(s): " + "; ".join(bad))
    return out, notes


def drift_report(df: pd.DataFrame, schema: list, warn_share: float = 0.05) -> list:
    """
    Plain-English warnings when new data looks different from the training data, e.g. prices now
    in dollars instead of rupees, a new product category, or a column that is suddenly empty.
    The model still predicts, but its answers for those rows are guesses outside its experience.
    df must already be aligned by check_columns(). Schemas from older versions (no stats) are skipped.
    With fewer than 20 rows every unusual value is reported; otherwise only when >= warn_share of rows.
    """
    notes = []
    n = len(df)
    if n == 0:
        return notes
    small = n < 20

    def worth(count):
        return count > 0 and (small or count / n >= warn_share)

    def share(count):
        return f"{count} row{'s' if count != 1 else ''}" if small else f"{count / n:.0%} of rows ({count})"

    for col in schema:
        name = col["name"]
        if name not in df.columns:
            continue
        s = df[name]
        miss_new = float(s.isna().mean())
        if "missing_share" in col and not small and miss_new >= col["missing_share"] + 0.2:
            notes.append(f"'{name}' is empty in {miss_new:.0%} of rows (was {col['missing_share']:.0%} in training). "
                         "Empty values get filled with a typical value, so these predictions are less reliable.")
        v = s.dropna()
        if col["kind"] == "number" and "min" in col and len(v):
            v = pd.to_numeric(v, errors="coerce").dropna()
            outside = int(((v < col["min"]) | (v > col["max"])).sum())
            if worth(outside):
                notes.append(f"'{name}': {share(outside)} outside the range seen in training "
                             f"({col['min']:g} to {col['max']:g}; new values {v.min():g} to {v.max():g}). "
                             "Check the units and the source; the model can only guess for values it never saw.")
            elif not small and len(v) >= 20 and not col["p01"] <= float(v.median()) <= col["p99"]:
                notes.append(f"'{name}': typical value is now {float(v.median()):g}, "
                             f"in training it was {col['median']:g}. The data may have changed.")
        elif col["kind"] == "text" and "values" in col and len(v):
            new = v.astype(str)
            unseen = ~new.isin(set(col["values"]))
            if worth(int(unseen.sum())):
                examples = list(new[unseen].unique()[:3])
                notes.append(f"'{name}': {share(int(unseen.sum()))} have value(s) never seen in training, "
                             f"e.g. {examples}. The model treats them as unknown.")
    return notes


ID_NAME = re.compile(r"(^id$|_id$|^id_|uuid|^index$|phone|email|^name$)", re.I)


def looks_like_id(s: pd.Series, name) -> bool:
    """An ID: named like one, or a CODE (one word, no spaces) that is different in every row. A whole number that
    is unique in every row can be a real measurement (house size on a small file), so it doesn't count (DATA-5);
    nor do phrases and sentences (those are free text, see find_free_text)."""
    n = len(s)
    if ID_NAME.search(str(name)):
        return True
    if n <= 20 or s.nunique() != n or pd.api.types.is_numeric_dtype(s):
        return False
    return bool((~s.dropna().astype(str).str.contains(r"\s")).mean() >= 0.9)


def id_columns(df: pd.DataFrame, columns) -> list:
    """ML-8: columns that identify a row instead of describing it. As model inputs they let the model memorise
    the training rows, which hurts real predictions. Decide on the training rows only."""
    return [c for c in columns if looks_like_id(df[c], c)]


def unusual_rows(df: pd.DataFrame, schema: list) -> np.ndarray:
    """One True/False per row: does this row have a value outside the training range, or a category never seen
    in training? The prediction log stores this per row (REL-3), so one odd row doesn't mark its whole batch.
    Empty values don't count (they are filled with a typical value). Columns without stats are skipped."""
    flag = np.zeros(len(df), dtype=bool)
    for col in schema:
        name = col["name"]
        if name not in df.columns:
            continue
        s = df[name]
        if col["kind"] == "number" and "min" in col:
            v = pd.to_numeric(s, errors="coerce")
            flag |= ((v < col["min"]) | (v > col["max"])).fillna(False).to_numpy()
        elif col["kind"] == "text" and "values" in col:
            flag |= (s.notna() & ~s.astype(str).isin(set(col["values"]))).to_numpy()
    return flag


# =====================================================================
# Confidence range for a test score
# =====================================================================
def bootstrap_ci(score_fn, y_true, y_pred, n: int = 500, seed: int = 42, level: float = 0.95, groups=None):
    """Re-scores the test set on n random resamples. Returns (low, high), or None if impossible.
    A wide range means the test set is too small to tell close models apart.
    groups: re-sample whole groups (customers of a group split, series of a forecast) instead of single rows.
    Rows of one group tend to be right or wrong together, so treating them as independent makes the range
    too narrow (ML-4)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.RandomState(seed)
    members = None
    if groups is not None:
        codes, uniq = pd.factorize(pd.Series(np.asarray(groups)).astype(str))
        members = [np.where(codes == k)[0] for k in range(len(uniq))]
    vals = []
    for _ in range(n):
        if members is not None:
            idx = np.concatenate([members[k] for k in rng.randint(0, len(members), len(members))])
        else:
            idx = rng.randint(0, len(y_true), len(y_true))
        try:
            vals.append(score_fn(y_true[idx], y_pred[idx]))
        except ValueError:
            continue
    if len(vals) < n // 2:
        return None
    a = (1 - level) / 2
    return round(float(np.quantile(vals, a)), 4), round(float(np.quantile(vals, 1 - a)), 4)


# =====================================================================
# Data report (shown after upload, before training)
# =====================================================================
def data_quality(df: pd.DataFrame, target: str = None, task: str = None, max_rows: int = 50000,
                 seed: int = 42) -> dict:
    """
    Facts about the table a person should know before training, each with a plain-English note.
    Returns {rows, duplicate_rows, constant_columns, mostly_empty, outliers[], correlated_pairs[],
             target{...}, notes[]}.
    """
    n = len(df)
    notes = []
    dups = int(df.duplicated().sum())
    if dups:
        notes.append(f"{dups} rows are exact copies of another row ({dups / n:.0%}). They are removed before "
                     "training (drop_duplicates), unless they are real repeated events.")
    feats = [c for c in df.columns if c != target]
    constant = [str(c) for c in feats if df[c].nunique(dropna=True) <= 1]
    if constant:
        notes.append(f"{constant} have the same value in every row, so they can't help. Consider ignoring them.")
    empty = {str(c): round(float(df[c].isna().mean()), 3) for c in feats if df[c].isna().mean() > 0.5}
    if empty:
        notes.append(f"{list(empty)} are more than half empty. Gaps are filled with a typical value, "
                     "which carries little information; check whether the data is really missing.")

    sample = df.sample(max_rows, random_state=seed) if n > max_rows else df
    nums = [c for c in feats if pd.api.types.is_numeric_dtype(sample[c]) and not pd.api.types.is_bool_dtype(sample[c])
            and sample[c].nunique() > 2]
    outliers = []
    for c in nums:
        v = sample[c].dropna()
        q1, q3 = v.quantile(0.25), v.quantile(0.75)
        iqr = q3 - q1
        if iqr <= 0:
            continue
        far = (v < q1 - 3 * iqr) | (v > q3 + 3 * iqr)   # "far out": 3x the middle range, not the usual 1.5x
        share = float(far.mean())
        if share >= 0.01:
            outliers.append({"column": str(c), "share": round(share, 4), "min": float(v.min()),
                             "max": float(v.max()), "typical_range": [float(q1), float(q3)]})
    outliers.sort(key=lambda r: -r["share"])
    if outliers:
        o = outliers[0]
        notes.append(f"{len(outliers)} number column(s) have extreme values, e.g. '{o['column']}': {o['share']:.1%} "
                     f"of rows are far outside the typical {o['typical_range'][0]:g} to {o['typical_range'][1]:g} "
                     f"(max {o['max']:g}). Check for typos or unit mix-ups; tree models cope, linear ones may not.")

    pairs = []
    if 2 <= len(nums) <= 200:
        corr = sample[nums].corr().abs()
        for i, a in enumerate(nums):
            for b in nums[i + 1:]:
                r = corr.loc[a, b]
                if r >= 0.95:
                    pairs.append({"columns": [str(a), str(b)], "correlation": round(float(r), 3)})
        pairs.sort(key=lambda p: -p["correlation"])
        pairs = pairs[:10]
    if pairs:
        p = pairs[0]["columns"]
        notes.append(f"{len(pairs)} pair(s) of columns move almost exactly together, e.g. '{p[0]}' and '{p[1]}'. "
                     "One of each pair is usually enough (or turn on 'remove near-duplicate columns').")

    tgt = None
    if target and target in df.columns:
        y = df[target].dropna()
        if task == "classification":
            counts = y.astype(str).value_counts()
            tgt = {"classes": {k: int(v) for k, v in counts.head(20).items()}, "n_classes": int(len(counts)),
                   "rarest_share": round(float(counts.min() / len(y)), 4) if len(y) else None}
            if len(counts) > 20:
                notes.append(f"'{target}' has {len(counts)} different answers. With that many, each one has few "
                             "examples; maybe group rare answers together, or predict a number instead.")
            elif len(y) and counts.min() / len(y) < 0.05:
                notes.append(f"'{counts.index[-1]}' is only {counts.min() / len(y):.1%} of the answers. Accuracy "
                             "will look high even for a useless model; look at recall and precision instead.")
            tiny = [k for k, v in counts.items() if v < 10]
            if tiny and len(counts) <= 20:
                notes.append(f"answer(s) {tiny[:5]} have fewer than 10 examples; the model can hardly learn them.")
        else:
            v = pd.to_numeric(y, errors="coerce").dropna()
            if len(v):
                tgt = {"min": float(v.min()), "median": float(v.median()), "max": float(v.max()),
                       "skewed": bool(v.median() > 0 and v.max() > 20 * v.median())}
                if tgt["skewed"]:
                    notes.append(f"'{target}' has a long tail (max {v.max():g} vs typical {v.median():g}). "
                                 "Consider 'transform_target' or MAE as the score.")
    if not notes:
        notes.append("Nothing unusual found: no duplicates, empty or constant columns, or extreme values.")
    return {"rows": n, "duplicate_rows": dups, "constant_columns": constant, "mostly_empty": empty,
            "outliers": outliers[:10], "correlated_pairs": pairs, "target": tgt, "notes": notes}


# =====================================================================
# Fairness: scores per group of a sensitive column
# =====================================================================
def _group_labels(s: pd.Series, max_groups: int = 8) -> pd.Series:
    """Many-valued numbers (age, income) become 4 equal-size bands; rare text values become 'other'."""
    s = s.copy()
    if pd.api.types.is_numeric_dtype(s) and s.nunique() > 10:
        bands = pd.qcut(s, 4, duplicates="drop").cat.codes          # -1 = empty
        lo, hi = s.groupby(bands).transform("min"), s.groupby(bands).transform("max")
        return pd.Series([f"{a:g} to {b:g}" if k >= 0 else "(empty)" for k, a, b in zip(bands, lo, hi)],
                         index=s.index)
    s = s.astype(str).where(s.notna(), "(empty)")
    keep = s.value_counts().index[:max_groups]
    return s.where(s.isin(keep), "other")


def group_report(y_true, y_pred, groups: pd.Series, task: str, positive=None, min_rows: int = 50,
                 min_cases: int = 20, column: str = None) -> dict:
    """
    How the model does for each group of a sensitive column (e.g. gender, age band) on the test rows.
    Two-class: how often each group is flagged (selection rate), recall, precision, accuracy.
    Multi-class: accuracy. Regression: average miss (MAE).
    Warnings, only between groups with at least min_rows rows (smaller groups are too noisy to judge):
      - selection rate of one group below 80% of another's (the "four-fifths rule")
      - recall differing by 10 points or more (only groups with >= min_cases real positive cases)
      - accuracy differing by 10 points or more (multi-class)
      - average miss of one group 1.5x another's
    """
    y_true, y_pred = pd.Series(np.asarray(y_true)), pd.Series(np.asarray(y_pred))
    g = _group_labels(pd.Series(np.asarray(groups)))
    rows = []
    for name, idx in g.groupby(g).groups.items():
        yt, yp = y_true.loc[idx], y_pred.loc[idx]
        r = {"group": str(name), "rows": int(len(idx)), "enough_rows": bool(len(idx) >= min_rows)}
        if task == "regression":
            r["mae"] = round(float(np.mean(np.abs(yt.astype(float) - yp.astype(float)))), 4)
            r["average_actual"] = round(float(yt.astype(float).mean()), 4)
        elif positive is not None:
            t, p = (yt == positive).values, (yp == positive).values
            r["cases"] = int(t.sum())
            r.update(actual_rate=round(float(t.mean()), 4), selection_rate=round(float(p.mean()), 4),
                     recall=round(float(metrics.recall_score(t, p, zero_division=0)), 4) if t.any() else None,
                     precision=round(float(metrics.precision_score(t, p, zero_division=0)), 4) if p.any() else None,
                     accuracy=round(float((t == p).mean()), 4))
        else:
            r["accuracy"] = round(float((yt.values == yp.values).mean()), 4)
        rows.append(r)
    rows.sort(key=lambda r: -r["rows"])
    ok = [r for r in rows if r["enough_rows"]]
    warnings = []
    label = f"'{column}'" if column else "this column"

    def spread(key):
        rows_ = [r for r in ok if key != "recall" or r.get("cases", 0) >= min_cases]
        vals = [(r[key], r["group"]) for r in rows_ if r.get(key) is not None]
        return (min(vals), max(vals)) if len(vals) >= 2 else (None, None)

    if task == "regression":
        lo, hi = spread("mae")
        if lo and lo[0] > 0 and hi[0] / lo[0] >= 1.5:
            warnings.append(f"Predictions for {label} = {hi[1]} miss by {hi[0]:g} on average, vs {lo[0]:g} "
                            f"for {lo[1]} ({hi[0] / lo[0]:.1f}x).")
    elif positive is not None:
        lo, hi = spread("selection_rate")
        if lo and hi[0] > 0 and lo[0] / hi[0] < 0.8:
            actual = {r["group"]: r["actual_rate"] for r in ok}
            warnings.append(f"The model says '{positive}' for {hi[0]:.0%} of {label} = {hi[1]} but only {lo[0]:.0%} "
                            f"of {lo[1]} (less than 4/5). In reality it was {actual[hi[1]]:.0%} vs "
                            f"{actual[lo[1]]:.0%}. Decide whether this difference is justified and acceptable.")
        lo, hi = spread("recall")
        if lo and hi[0] - lo[0] >= 0.1:
            warnings.append(f"It catches {hi[0]:.0%} of the real '{positive}' cases in {hi[1]} but only "
                            f"{lo[0]:.0%} in {lo[1]}: one group's cases are missed more often.")
    else:
        lo, hi = spread("accuracy")
        if lo and hi[0] - lo[0] >= 0.1:
            warnings.append(f"Accuracy is {hi[0]:.0%} for {label} = {hi[1]} but {lo[0]:.0%} for {lo[1]}.")
    small = [r["group"] for r in rows if not r["enough_rows"]]
    notes = [f"group(s) {small} have fewer than {min_rows} test rows, too few to judge"] if small else []
    few_cases = [r["group"] for r in ok if r.get("cases") is not None and r["cases"] < min_cases]
    if few_cases:
        notes.append(f"group(s) {few_cases} have fewer than {min_cases} real '{positive}' cases, "
                     "too few to compare how many are caught")
    return {"column": column, "groups": rows, "warnings": warnings, "notes": notes}


# =====================================================================
# Joining other files (data.joins)
# =====================================================================
JOIN_DUPLICATES = ("error", "first", "last", "sum", "mean", "count")
JOIN_FILLS = ("none", "ffill", "zero")


def normalize_joins(joins):
    """YAML reads an unquoted `on:` key as the boolean True (on/off/yes/no are booleans in YAML 1.1), and JSON
    then turns it into "true". Put it back under "on", in place, so `on: [date]` just works."""
    for j in joins if isinstance(joins, list) else []:
        if isinstance(j, dict) and "on" not in j:
            for k in (True, "true", "True"):
                if k in j:
                    j["on"] = j.pop(k)
                    break
    return joins


def join_errors(joins) -> list:
    """Plain-English problems with a data.joins list (empty = OK)."""
    normalize_joins(joins)
    if joins in (None, []):
        return []
    if not isinstance(joins, list) or not all(isinstance(j, dict) for j in joins):
        return ["data.joins must be a list like [{path: holidays.csv, on: [date]}]"]
    errors = []
    for i, j in enumerate(joins, 1):
        on = j.get("on")
        on = [on] if isinstance(on, str) else on
        if not j.get("path"):
            errors.append(f"data.joins #{i}: path is required (the file to join)")
        if not isinstance(on, list) or not on or not all(isinstance(c, str) for c in on):
            errors.append(f"data.joins #{i}: on must name the matching column(s), e.g. [date] or [date, store_nbr]")
        if j.get("how", "left") not in ("left", "inner"):
            errors.append(f"data.joins #{i}: how must be left (keep every row) or inner (keep matched rows only)")
        if j.get("duplicates", "error") not in JOIN_DUPLICATES:
            errors.append(f"data.joins #{i}: duplicates must be one of {list(JOIN_DUPLICATES)}")
        if j.get("fill", "none") not in JOIN_FILLS:
            errors.append(f"data.joins #{i}: fill must be one of {list(JOIN_FILLS)}")
        if not isinstance(j.get("known_in_advance", False), bool):
            errors.append(f"data.joins #{i}: known_in_advance must be true or false")
        if j.get("where") is not None and not isinstance(j.get("where"), dict):
            errors.append(f"data.joins #{i}: where must look like {{locale: National}} (column: value)")
        for k in ("columns",):
            if j.get(k) is not None and not (isinstance(j[k], list) and all(isinstance(c, str) for c in j[k])):
                errors.append(f"data.joins #{i}: {k} must be a list of column names")
    return errors


def joined_columns_static(joins) -> dict:
    """{column: known_in_advance} for the columns a join is known to add without reading its file
    (columns listed in `columns`, the indicator, the count). Used by the settings check."""
    out = {}
    for j in normalize_joins(joins) or []:
        if not isinstance(j, dict):
            continue
        prefix, known = j.get("prefix") or "", j.get("known_in_advance") is True
        cols = ["count"] if j.get("duplicates") == "count" else list(j.get("columns") or [])
        for c in cols:
            out[f"{prefix}{c}"] = known
        if j.get("indicator"):
            out[j["indicator"]] = known
    return out


def _same(series: pd.Series, value) -> pd.Series:
    """Equality that ignores type and case: True == 'true' == 'True', 5 == '5'."""
    return series.astype(str).str.strip().str.lower() == str(value).strip().lower()


def _order_key(right: pd.DataFrame, on: list, i: int, dayfirst: bool = False) -> str:
    """The matching column that gives the order for fill: ffill: a date column if there is one, else a number."""
    dates = [k for k in on if not pd.api.types.is_numeric_dtype(right[k])
             and parse_time(right[k], dayfirst).notna().mean() > 0.9]
    numbers = [k for k in on if pd.api.types.is_numeric_dtype(right[k])]
    if dates or numbers:
        return (dates or numbers)[-1]
    raise ValueError(f"data.joins #{i}: fill: ffill needs a date (or number) among the matching columns {on}, "
                     "to know which value came last. Use fill: zero or none instead")


def _fill_as_of(out: pd.DataFrame, values: pd.DataFrame, on: list, cols: list, name: str, i: int,
                notes: list, dayfirst: bool = False) -> pd.DataFrame:
    """fill: ffill. Each row gets the other file's last non-empty value at or before its own date (per value of the
    other matching columns, e.g. per store). Only the other file is used, never other rows of your table, so the
    exam rows can't change the training rows (CLAUDE.md rule 2), and prediction gets exactly the same values.
    Dates are compared as dates, not text (1/10 comes after 1/9), and nothing is filled backwards: rows before the
    first known value stay empty (DATA-2)."""
    order = _order_key(values, on, i, dayfirst)
    by = [k for k in on if k != order]
    lt, rt = parse_time(out[order], dayfirst), parse_time(values[order], dayfirst)
    if pd.api.types.is_numeric_dtype(lt) != pd.api.types.is_numeric_dtype(rt):
        raise ValueError(f"data.joins #{i}: '{order}' is a date in one file and a number in the other")
    left = pd.DataFrame({"__t": lt.values, "__row": np.arange(len(out))})
    for b in by:
        left[f"__by_{b}"] = out[b].astype(str).str.strip().values
    left = left[left["__t"].notna()].sort_values("__t", kind="stable")
    before = 0
    for c in cols:
        r = pd.DataFrame({"__t": rt.values, c: values[c].values})
        for b in by:
            r[f"__by_{b}"] = values[b].astype(str).str.strip().values
        r = r.dropna(subset=["__t", c]).sort_values("__t", kind="stable")
        m = pd.merge_asof(left, r, on="__t", by=[f"__by_{b}" for b in by] or None, direction="backward")
        filled = out[c].copy()
        filled.iloc[m["__row"].values] = m[c].values
        before = max(before, int(filled.iloc[left["__row"].values].isna().sum()))
        out[c] = filled
    if before:
        notes.append(f"{name}: {before} row(s) come before the first known value and stay empty "
                     "(fill: ffill never copies a later value back)")
    return out


def apply_joins(df: pd.DataFrame, joins: list, base_dir=None, notes: list = None, dayfirst: bool = False,
                added: dict = None) -> pd.DataFrame:
    """
    Adds columns from other CSV files by matching key columns, one file after another (a "left join":
    every row of your table stays, and gets the matching values, or empty if there is no match).

    Each join: {path, on: [keys], columns?: [...], where?: {col: value}, duplicates?: error|first|last|sum|mean|count,
                indicator?: name of a new 1/0 column "this row had a match", fill?: none|ffill|zero, prefix?, how?: left|inner}
    - where:      keep only matching rows of the other file first (e.g. only national holidays)
    - duplicates: what to do when the other file has several rows for one key (e.g. two holidays on one day);
                  'error' (default) stops with an explanation, because silently picking one hides a decision
    - fill:       ffill = the other file's last known value on or before each row's date (prices missing on
                  weekends; leading gaps stay empty), zero = 0
    - known_in_advance: forecasts only; true = these values are also known for the future (holidays, planned
                  promotions). Recorded in `added` ({new column: known_in_advance}) when given.
    Raises ValueError with a plain-English message.
    """
    from pathlib import Path
    notes = notes if notes is not None else []
    added = added if added is not None else {}
    for i, j in enumerate(normalize_joins(joins) or [], 1):
        path = Path(j["path"])
        if not path.is_absolute() and base_dir is not None:
            path = Path(base_dir) / path
        if not path.exists():
            raise ValueError(f"data.joins #{i}: file not found: {path}")
        name = path.name if not j.get("dataset_id") else j.get("label") or path.name
        right = pd.read_csv(path)
        on = [j["on"]] if isinstance(j["on"], str) else list(j["on"])
        for side, frame in (("your table", df), (name, right)):
            missing = [c for c in on if c not in frame.columns]
            if missing:
                raise ValueError(f"data.joins #{i}: matching column(s) {missing} not found in {side}. "
                                 f"Its columns are: {list(frame.columns)}")
        for col, value in (j.get("where") or {}).items():
            if col not in right.columns:
                raise ValueError(f"data.joins #{i}: where-column '{col}' not found in {name}")
            right = right[_same(right[col], value)]
        # columns: [] = bring no columns (e.g. only the indicator); missing = bring every non-key column
        cols = list(j["columns"]) if j.get("columns") is not None else [c for c in right.columns if c not in on]
        bad = [c for c in cols if c not in right.columns]
        if bad:
            raise ValueError(f"data.joins #{i}: column(s) {bad} not found in {name}")
        right = right[on + cols].copy()
        dup = int(right.duplicated(on).sum())
        how = j.get("duplicates", "error")
        if dup:
            if how == "error":
                raise ValueError(
                    f"data.joins #{i}: {name} has {dup} extra row(s) for the same {on} (e.g. two events on one day). "
                    "Choose what to do with duplicates: first, last, sum, mean or count (number of rows)")
            if how in ("first", "last"):
                right = right.drop_duplicates(on, keep=how)
            else:
                g = right.groupby(on, sort=False)
                if how == "count":
                    right = g.size().rename(f"{j.get('prefix') or ''}count").reset_index()
                    cols = [right.columns[-1]]
                else:
                    num = [c for c in cols if pd.api.types.is_numeric_dtype(right[c])]
                    rest = [c for c in cols if c not in num]
                    parts = [getattr(g[num], how)()] if num else []
                    if rest:
                        parts.append(g[rest].first())
                    right = pd.concat(parts, axis=1).reset_index()
            notes.append(f"{name}: {dup} duplicate row(s) for the same {on} combined by '{how}'")
        prefix = j.get("prefix") or ""
        rename = {c: f"{prefix}{c}" for c in cols if prefix}
        clash = [rename.get(c, c) for c in cols if rename.get(c, c) in df.columns]
        if clash:   # never overwrite a column of your table silently
            auto = f"{path.stem}_"
            rename.update({c: f"{prefix or auto}{c}" for c in cols if rename.get(c, c) in df.columns})
            notes.append(f"{name}: column(s) {clash} already exist in your table; renamed to "
                         f"{[rename[c] for c in cols if rename.get(c) and rename[c].startswith(prefix or auto)]}")
        right = right.rename(columns=rename)
        new_cols = [rename.get(c, c) for c in cols]
        if j.get("indicator"):
            right[j["indicator"]] = 1
            new_cols.append(j["indicator"])
        # match keys as text (5 == "5", dates read the same way on both sides), keep the original key columns
        keys = [f"__key_{k}" for k in on]
        values = right[on + [rename.get(c, c) for c in cols]].copy()   # for fill: ffill (as of a date)
        left = df.assign(**{kk: df[k].astype(str).str.strip() for kk, k in zip(keys, on)})
        right = right.assign(**{kk: right[k].astype(str).str.strip() for kk, k in zip(keys, on)}).drop(columns=on)
        out = left.merge(right, on=keys, how=j.get("how", "left"), validate="many_to_one").drop(columns=keys)
        out.index = df.index if len(out) == len(df) else out.index
        matched = out[new_cols[-1]].notna() if new_cols else pd.Series(False, index=out.index)
        if j.get("indicator"):
            out[j["indicator"]] = out[j["indicator"]].fillna(0).astype(int)
        fill = j.get("fill", "none")
        if fill == "zero":
            out[new_cols] = out[new_cols].fillna(0)
        elif fill == "ffill":   # the other file's last known value on or before each row's date
            out = _fill_as_of(out, values, on, [rename.get(c, c) for c in cols], name, i, notes, dayfirst)
        added.update({c: j.get("known_in_advance") is True for c in new_cols})
        notes.append(f"joined {name} on {on}: added {new_cols}; {int((~matched).sum())} of {len(out)} rows had no match"
                     + (f" (filled: {fill})" if fill != "none" else ""))
        df = out
    return df
