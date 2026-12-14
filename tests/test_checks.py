"""Fast unit tests for src/checks.py (no PyCaret, no training)."""
import numpy as np
import pandas as pd
import pytest

from checks import best_threshold, bootstrap_ci, check_columns, feature_schema, leakage_report, \
    resolve_threshold_metric, split_data
from conftest import churn_like


# ---------------------------------------------------------------- split
def test_random_split_is_stratified(churn_df):
    train, test, _ = split_data(churn_df, "churn", "classification", test_size=0.25)
    assert len(test) == 150
    assert abs((train.churn == "yes").mean() - (test.churn == "yes").mean()) < 0.02


def test_group_split_never_shares_a_group():
    df = churn_like(400)
    df["customer"] = df.index // 4            # 4 rows per customer
    train, test, notes = split_data(df, "churn", "classification", method="group", group_column="customer")
    assert set(train.customer).isdisjoint(test.customer)
    assert "none shared" in notes[0]


def test_group_split_treats_missing_group_as_own_group():
    df = churn_like(100)
    df["customer"] = df.index // 2
    df.loc[:9, "customer"] = np.nan
    train, test, notes = split_data(df, "churn", "classification", method="group", group_column="customer")
    assert len(train) + len(test) == 100
    assert any("empty" in n for n in notes)


def test_time_split_trains_on_past_tests_on_future():
    df = churn_like(200)
    df["day"] = pd.date_range("2024-01-01", periods=200).astype(str)
    df = df.sample(frac=1, random_state=1)  # shuffled on purpose
    train, test, _ = split_data(df, "churn", "classification", method="time", time_column="day", test_size=0.2)
    assert len(test) == 40
    assert pd.to_datetime(train.day).max() < pd.to_datetime(test.day).min()


def test_time_split_drops_unreadable_dates():
    df = churn_like(50)
    df["day"] = pd.date_range("2024-01-01", periods=50).astype(str)
    df.loc[0, "day"] = "not a date"
    train, test, notes = split_data(df, "churn", "classification", method="time", time_column="day")
    assert len(train) + len(test) == 49
    assert any("could not be read" in n for n in notes)


def test_split_rejects_unknown_column(churn_df):
    with pytest.raises(ValueError):
        split_data(churn_df, "churn", "classification", method="group", group_column="nope")


# ---------------------------------------------------------------- leakage
def test_leak_is_flagged_and_honest_columns_are_not():
    report = leakage_report(churn_like(800, leak=True), "churn", "classification")
    by_col = {r["column"]: r for r in report}
    assert by_col["refund_amount"]["suspicious"]
    assert by_col["refund_amount"]["score"] > 0.99
    assert not by_col["tenure"]["suspicious"]
    assert not by_col["customer_id"]["suspicious"]   # a unique ID must not look predictive


def test_sorted_id_column_is_flagged():
    df = churn_like(600).sort_values("churn").reset_index(drop=True)
    df["row_id"] = np.arange(len(df))     # ID that follows the answer = classic leak
    by_col = {r["column"]: r for r in leakage_report(df, "churn", "classification")}
    assert by_col["row_id"]["suspicious"]


def test_leakage_regression_and_multiclass():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=500), "noise": rng.normal(size=500)})
    df["y"] = df.x * 3
    reg = {r["column"]: r for r in leakage_report(df, "y", "regression")}
    assert reg["x"]["suspicious"] and reg["x"]["metric"] == "R2"
    assert not reg["noise"]["suspicious"]
    df["cls"] = pd.cut(df.x, 3, labels=["a", "b", "c"]).astype(str)
    mc = {r["column"]: r for r in leakage_report(df.drop(columns="y"), "cls", "classification")}
    assert mc["x"]["suspicious"] and not mc["noise"]["suspicious"]


# ---------------------------------------------------------------- threshold
def test_threshold_moves_down_for_rare_class():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.05).astype(int)
    # an under-confident model: positives get ~0.3, negatives ~0.1
    p = np.clip(np.where(y == 1, 0.3, 0.1) + rng.normal(0, 0.07, 5000), 0, 1)
    res = best_threshold(y, p, "F1")
    assert res["threshold"] < 0.5
    assert res["score"] > res["default_score"] + 0.3


def test_threshold_prefers_half_on_ties():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.0, 0.0, 1.0, 1.0])      # every cut-off is perfect
    assert best_threshold(y, p, "F1")["threshold"] == 0.5


def test_f2_and_f05_pull_in_opposite_directions():
    rng = np.random.default_rng(1)
    y = (rng.random(3000) < 0.2).astype(int)
    p = np.clip(0.5 * y + rng.normal(0.25, 0.2, 3000), 0, 1)
    assert best_threshold(y, p, "F2")["threshold"] < best_threshold(y, p, "F0.5")["threshold"]


def test_auto_threshold_metric():
    assert resolve_threshold_metric("auto", "Recall") == "F2"
    assert resolve_threshold_metric("auto", "Prec.") == "F0.5"
    assert resolve_threshold_metric("auto", "AUC") == "F1"
    assert resolve_threshold_metric("MCC", "Recall") == "MCC"


# ---------------------------------------------------------------- columns at predict time
def test_check_columns(churn_df):
    X = churn_df.drop(columns=["churn"])
    schema = feature_schema(X)
    # reordered + extra column -> fine, back in training order
    out, notes = check_columns(X[X.columns[::-1]].assign(extra=1), schema)
    assert list(out.columns) == list(X.columns) and "extra" in notes[0]
    # missing column -> error naming it
    with pytest.raises(ValueError, match="tenure"):
        check_columns(X.drop(columns=["tenure"]), schema)
    # text in a number column -> error with an example
    bad = X.astype({"monthly": str})
    bad.loc[0, "monthly"] = "n/a"
    with pytest.raises(ValueError, match="n/a"):
        check_columns(bad, schema)
    # numbers stored as text are converted, not rejected
    out, _ = check_columns(X.astype({"monthly": str}), schema)
    assert pd.api.types.is_numeric_dtype(out.monthly)


# ---------------------------------------------------------------- confidence range
def test_bootstrap_ci_contains_score_and_shrinks_with_more_rows():
    rng = np.random.default_rng(0)
    acc = lambda a, b: float((a == b).mean())   # noqa: E731
    small = rng.random(100) < 0.8
    big = rng.random(5000) < 0.8
    lo_s, hi_s = bootstrap_ci(acc, small, np.ones(100, bool))
    lo_b, hi_b = bootstrap_ci(acc, big, np.ones(5000, bool))
    assert lo_s <= small.mean() <= hi_s
    assert (hi_b - lo_b) < (hi_s - lo_s) / 3
