"""Fast unit tests for v0.4.0: data report, fairness report, per-row reasons."""
import numpy as np
import pandas as pd

from checks import data_quality, group_report
from conftest import churn_like
from explain import explain_rows, reason_text


# ---------------------------------------------------------------- data report
def test_data_report_finds_the_problems():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({"a": rng.normal(0, 1, n), "country": "IN", "notes": [None] * 300 + ["x", "z"] * 50,
                       "income": np.r_[rng.normal(50, 5, n - 10), [5000] * 10],
                       "y": np.r_[["no"] * 390, ["yes"] * 10]})
    df["a_copy"] = df["a"] * 2 + 0.001 * rng.normal(size=n)
    df = pd.concat([df, df.iloc[:5]])                       # 5 duplicate rows
    q = data_quality(df, "y", "classification")
    assert q["duplicate_rows"] == 5 and q["constant_columns"] == ["country"]
    assert list(q["mostly_empty"]) == ["notes"]
    assert q["outliers"][0]["column"] == "income"
    assert q["correlated_pairs"][0]["columns"] == ["a", "a_copy"]
    assert q["target"]["classes"] == {"no": 395, "yes": 10} and q["target"]["rarest_share"] < 0.05
    assert len(q["notes"]) == 6            # one plain-English note per finding (incl. the rare answer)


def test_data_report_clean_data_says_so():
    q = data_quality(churn_like(500).drop(columns=["customer_id"]), "churn", "classification")
    assert q["notes"] == ["Nothing unusual found: no duplicates, empty or constant columns, or extreme values."]


# ---------------------------------------------------------------- fairness
def test_group_report_flags_unfair_model():
    rng = np.random.default_rng(0)
    n = 2000
    g = rng.choice(["f", "m"], n)
    y = np.where(rng.random(n) < 0.3, "yes", "no")
    # the model catches 80% of real cases for m but only 40% for f
    caught = rng.random(n) < np.where(g == "m", 0.8, 0.4)
    pred = np.where((y == "yes") & caught, "yes", "no")
    r = group_report(y, pred, pd.Series(g), "classification", positive="yes", column="gender")
    assert {x["group"] for x in r["groups"]} == {"f", "m"}
    assert len(r["warnings"]) == 2          # flagged less often AND fewer real cases caught
    assert any("catches" in w for w in r["warnings"])


def test_group_report_fair_model_numeric_bands_and_small_groups():
    rng = np.random.default_rng(1)
    n = 2000
    age = rng.integers(18, 80, n)
    y = np.where(rng.random(n) < 0.3, "yes", "no")
    pred = np.where(rng.random(n) < 0.9, y, np.where(y == "yes", "no", "yes"))   # 90% right for everyone
    r = group_report(y, pred, pd.Series(age), "classification", positive="yes", column="age")
    assert len(r["groups"]) == 4 and r["warnings"] == []            # age -> 4 bands, no gap
    small = group_report(y[:60], pred[:60], pd.Series(["a"] * 55 + ["b"] * 5), "classification", positive="yes")
    assert small["notes"] and small["warnings"] == []


def test_group_report_regression():
    y = np.r_[np.full(100, 10.0), np.full(100, 10.0)]
    pred = np.r_[np.full(100, 11.0), np.full(100, 13.0)]           # misses 1 vs 3
    r = group_report(y, pred, pd.Series(["a"] * 100 + ["b"] * 100), "regression", column="region")
    assert len(r["warnings"]) == 1 and "3.0x" in r["warnings"][0]


# ---------------------------------------------------------------- reasons
def test_reasons_follow_the_model():
    bg = pd.DataFrame({"a": np.linspace(0, 10, 30), "b": np.linspace(0, 10, 30), "c": ["x", "y"] * 15})
    score = lambda d: 0.1 * d["a"].astype(float).values + 0.01 * d["b"].astype(float).values  # noqa: E731
    X = pd.DataFrame({"a": [10.0, 0.0], "b": [5.0, 5.0], "c": ["x", "y"]})
    r = explain_rows(score, X, bg)
    assert r[0][0]["column"] == "a" and abs(r[0][0]["effect"] - 0.5) < 1e-6     # 0.1 * (10 - mean 5)
    assert r[1][0]["column"] == "a" and r[1][0]["effect"] < 0
    assert all(x["column"] != "c" for x in r[0])                               # c has no effect
    assert reason_text(r[0][0], "chance") == "a = 10 (+50 pts)"


def test_reasons_multiclass_explains_predicted_class():
    bg = pd.DataFrame({"a": np.linspace(-1, 1, 20)})

    def proba(d):
        a = d["a"].values.astype(float)
        p0 = 1 / (1 + np.exp(4 * a))
        return np.c_[p0, 1 - p0, np.zeros_like(a)]
    r = explain_rows(proba, pd.DataFrame({"a": [1.0, -1.0]}), bg)
    assert r[0][0]["effect"] > 0 and r[1][0]["effect"] > 0   # each row pushed TOWARDS its own predicted class
