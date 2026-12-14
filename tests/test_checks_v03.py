"""Fast unit tests for the v0.3.0 checks: sampling, free text, drift, cut-off reliability."""
import numpy as np
import pandas as pd

from checks import best_threshold, check_columns, drift_report, feature_schema, find_free_text, \
    sample_rows, threshold_gain_share
from conftest import churn_like

SENTENCES = ["the internet keeps dropping every evening and support never calls back",
             "billing charged me twice this month please refund the extra amount soon",
             "very happy with the new plan but the app crashes when I open my bill",
             "moved house and want to keep my number, nobody could tell me how to do it"]


# ---------------------------------------------------------------- sample
def test_sample_keeps_class_share_and_order():
    df = churn_like(5000, seed=1)
    out, note = sample_rows(df, 1000, "churn", "classification")
    assert abs(len(out) - 1000) <= 2 and "quick look" in note
    assert abs((out.churn == "yes").mean() - (df.churn == "yes").mean()) < 0.005
    assert out.index.is_monotonic_increasing          # original order kept (time split needs it)


def test_sample_keeps_groups_whole_and_is_noop_when_small():
    df = churn_like(3000)
    df["customer"] = df.index // 5
    out, _ = sample_rows(df, 600, "churn", "classification", group_column="customer")
    assert len(out) <= 600 and (out.groupby("customer").size() == 5).all()
    same, note = sample_rows(df, 10000, "churn", "classification")
    assert len(same) == len(df) and note is None


# ---------------------------------------------------------------- free text
def test_free_text_found_but_not_names_or_categories():
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({
        "complaint": [f"{rng.choice(SENTENCES)} (ticket {i})" for i in range(n)],
        "name": [f"Smith, Mr. John {i}" for i in range(n)],          # unique but short
        "contract": rng.choice(["month", "year"], n),                # category
        "notes": rng.choice(SENTENCES, n),                           # long, but only 4 different values
        "tenure": rng.integers(1, 70, n)})
    assert [t["column"] for t in find_free_text(df)] == ["complaint"]


# ---------------------------------------------------------------- drift
def train_frame(n=500, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"price": rng.uniform(100, 1000, n), "plan": rng.choice(["basic", "pro"], n),
                         "age": rng.integers(18, 80, n).astype(float)})


def test_schema_records_normal_values():
    s = {c["name"]: c for c in feature_schema(train_frame())}
    assert 100 <= s["price"]["min"] < s["price"]["p01"] < s["price"]["p99"] < s["price"]["max"] <= 1000
    assert sorted(s["plan"]["values"]) == ["basic", "pro"] and s["age"]["missing_share"] == 0


def test_no_drift_warning_on_similar_data():
    schema = feature_schema(train_frame())
    new, _ = check_columns(train_frame(300, seed=1), schema)
    assert drift_report(new, schema) == []


def test_drift_catches_units_new_category_and_empty_column():
    schema = feature_schema(train_frame())
    new = train_frame(300, seed=1)
    new["price"] = new["price"] / 80                  # rupees -> dollars: everything below the training range
    new.loc[:59, "plan"] = "enterprise"               # 20% never-seen category
    new.loc[:149, "age"] = np.nan                     # half empty (was 0%)
    notes = drift_report(*[check_columns(new, schema)[0], schema])
    text = " ".join(notes)
    assert len(notes) == 3 and "'price'" in text and "enterprise" in text and "'age' is empty" in text


def test_drift_single_row_reports_any_unusual_value():
    schema = feature_schema(train_frame())
    row = pd.DataFrame([{"price": 50000.0, "plan": "pro", "age": 40.0}])
    notes = drift_report(row, schema)
    assert len(notes) == 1 and "1 row" in notes[0]
    assert drift_report(pd.DataFrame([{"price": 500.0, "plan": "pro", "age": 40.0}]), schema) == []


def test_drift_skips_old_schemas():
    old = [{"name": "price", "kind": "number"}, {"name": "plan", "kind": "text"}]
    assert drift_report(pd.DataFrame({"price": [1e9], "plan": ["x"]}), old) == []


# ---------------------------------------------------------------- cut-off reliability
def test_good_range_contains_best_cutoff():
    rng = np.random.default_rng(0)
    y = rng.random(3000) < 0.2
    p = np.clip(0.35 * y + rng.normal(0.2, 0.15, 3000), 0, 1)
    r = best_threshold(y, p, "F1")
    lo, hi = r["good_range"]
    assert lo <= r["threshold"] <= hi and hi - lo >= 0.01


def test_gain_share_high_for_real_gain_low_for_noise():
    rng = np.random.default_rng(0)
    # real gain: positives score ~0.35, so 50% misses most of them
    y = rng.random(3000) < 0.2
    p = np.clip(0.3 * y + rng.normal(0.1, 0.1, 3000), 0, 1)
    thr = best_threshold(y, p, "F1")["threshold"]
    assert threshold_gain_share(y, p, thr, "F1") >= 0.95
    # tiny, noisy data: a cut-off a bit off 0.5 doesn't reliably win
    y2 = rng.random(60) < 0.4
    p2 = np.clip(0.4 * y2 + rng.normal(0.3, 0.25, 60), 0, 1)
    assert threshold_gain_share(y2, p2, 0.45, "F1") < 0.9
