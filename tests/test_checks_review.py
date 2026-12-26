"""Checks added after the 2026-12-14 review: dates (DATA-1, DATA-3), honesty warnings (ML-1..ML-4, EXAM-3),
drift per row (REL-3). Fast: no PyCaret."""
import numpy as np
import pandas as pd
import pytest

from checks import apply_joins, parse_time, read_dates, split_data


# ---------------------------------------------------------------- DATA-1: mixed date formats
def three_formats(n=300):
    days = pd.date_range("2024-01-01", periods=n)
    fmt = ["%Y-%m-%d", "%m/%d/%Y", "%b %d %Y"]
    return days, pd.Series([d.strftime(fmt[i % 3]) for i, d in enumerate(days)])


def test_mixed_date_formats_all_read():
    days, text = three_formats()
    assert (read_dates(text, "when") == days).all()
    df = pd.DataFrame({"when": text, "x": range(300), "y": [0, 1] * 150})
    train, test, notes = split_data(df, "y", "classification", method="time", time_column="when", test_size=0.25)
    assert len(train) + len(test) == 300 and not any("removed" in n for n in notes)


def test_unreadable_dates_stop_the_run():
    _, text = three_formats()
    text[::10] = "unknown"                                   # 10% unreadable
    with pytest.raises(ValueError) as e:
        read_dates(text, "when")
    msg = str(e.value)
    assert "'when'" in msg and "30 of 300" in msg and msg.count("unknown") >= 1 and "dayfirst" in msg


def test_a_few_unreadable_dates_are_removed_with_a_note():
    _, text = three_formats()
    text[:6] = "??"                                           # 2%: removed, with a note
    df = pd.DataFrame({"when": text, "y": [0, 1] * 150})
    train, test, notes = split_data(df, "y", "classification", method="time", time_column="when", test_size=0.2)
    assert len(train) + len(test) == 294 and any("removed 6 rows" in n for n in notes)


def test_dayfirst_option():
    text = pd.Series(["03/04/2024", "13/04/2024", "2024-04-20"])
    assert list(read_dates(text, "d", dayfirst=True).dt.month) == [4, 4, 4]
    assert read_dates(pd.Series(["03/04/2024"]), "d").iloc[0].month == 3    # US order by default


def test_numbers_stay_numbers_and_empty_values_are_not_counted():
    assert list(parse_time(pd.Series([2001, 2002]))) == [2001.0, 2002.0]
    s = pd.Series(["2024-01-01", None, "", "2024-01-03"])
    out = read_dates(s, "d")
    assert out.notna().sum() == 2


def test_join_keys_in_mixed_formats(tmp_path):
    oil = pd.DataFrame({"date": ["2024-01-01", "2024-01-03"], "price": [70.0, 72.0]})
    oil.to_csv(tmp_path / "oil.csv", index=False)
    sales = pd.DataFrame({"date": ["2024-01-02", "01/04/2024", "Jan 3 2024"], "sales": [1, 2, 3]})
    out = apply_joins(sales, [{"path": str(tmp_path / "oil.csv"), "on": ["date"], "fill": "ffill"}])
    assert list(out["price"]) == [70.0, 72.0, 72.0]


def test_dayfirst_is_validated():
    import yaml
    from conftest import ROOT
    from utils import config_errors
    p = yaml.safe_load((ROOT / "params.yaml").read_text())
    p["data"]["dayfirst"] = "yes"
    assert any("dayfirst" in e for e in config_errors(p))


def test_ingest_keeps_every_row_with_mixed_dates(tmp_path):
    from test_test_rows import ingest
    _, text = three_formats()
    df = pd.DataFrame({"when": text, "x": np.arange(300), "y": ["a", "b"] * 150})
    train, test, checks = ingest(tmp_path, df, target="y", split="time", time_column="when", test_size=0.2,
                                 leakage_check="off")
    assert len(train) + len(test) == 300


# ---------------------------------------------------------------- DATA-3: time split on a date boundary
def test_time_split_never_splits_a_date():
    days = pd.date_range("2024-01-01", periods=10).repeat(7).astype(str)          # 7 rows per day
    df = pd.DataFrame({"day": days, "y": [0, 1] * 35})
    train, test, notes = split_data(df, "y", "classification", method="time", time_column="day", test_size=0.25)
    assert not set(train["day"]) & set(test["day"])                              # no day in both
    assert train["day"].max() < test["day"].min()                                # "train is everything before X"
    assert len(train) + len(test) == 70
    note = next(n for n in notes if n.startswith("time split"))
    assert f"before {pd.Timestamp(test['day'].min())}" in note
    assert any("test share" in n and "25%" in n for n in notes)                  # real share differs: reported


def test_time_split_with_one_date_only_is_refused():
    df = pd.DataFrame({"day": ["2024-01-01"] * 20, "y": [0, 1] * 10})
    with pytest.raises(ValueError, match="at least 2 different"):
        split_data(df, "y", "classification", method="time", time_column="day")


# ---------------------------------------------------------------- ML-1: a model with no skill is flagged
def test_skill_warnings():
    from checks import exam_skill_warnings, skill_check
    dummy = {"AUC": 0.5, "F1": 0.0, "Accuracy": 0.7}
    weak = skill_check("classification", {"AUC": 0.51, "F1": 0.31, "Accuracy": 0.69}, dummy, "F1")
    assert not weak["beats_dummy"] and "guess" in weak["warning"] and "0.51" in weak["warning"]
    good = skill_check("classification", {"AUC": 0.81, "F1": 0.6, "Accuracy": 0.8}, dummy, "F1")
    assert good["beats_dummy"] and good["warning"] is None
    # accuracy as the score on imbalanced data: 0.70 vs 0.70 is no skill even with AUC 0.6
    assert not skill_check("classification", {"AUC": 0.6, "Accuracy": 0.705}, dummy, "Accuracy")["beats_dummy"]
    reg = skill_check("regression", {"R2": 0.005, "MAE": 9.9}, {"R2": -0.001, "MAE": 10.0}, "MAE")
    assert not reg["beats_dummy"]
    assert skill_check("regression", {"R2": 0.4, "MAE": 7.0}, {"R2": 0.0, "MAE": 10.0}, "MAE")["beats_dummy"]
    assert skill_check("classification", {"AUC": 0.8}, None, "AUC")["beats_dummy"]     # no dummy score: no claim
    w = exam_skill_warnings(auc_ci=(0.47, 0.58), share_flagged=0.99, actual_rate=0.3, positive="yes")
    assert len(w) == 2 and "0.5" in w[0] and "99%" in w[1]
    assert exam_skill_warnings(auc_ci=(0.7, 0.8), share_flagged=0.35, actual_rate=0.3, positive="yes") == []
    assert exam_skill_warnings(auc_ci=None, share_flagged=0.97, actual_rate=0.96, positive="yes") == []   # really 96% yes


# ---------------------------------------------------------------- ML-2: macro F1 for "every answer counts"
def test_macro_f1_punishes_missing_rare_class():
    from checks import classification_scores
    y = np.array(["a"] * 490 + ["b"] * 490 + ["rare"] * 20)        # 2% rare class
    pred = np.where(y == "rare", "a", y)                              # never predicts the rare class
    s = classification_scores(y, pred)
    assert s["f1"] > 0.95                                             # weighted F1 hides it
    assert s["f1_macro"] < 0.7                                         # macro F1 shows it
    perfect = classification_scores(y, y)
    assert perfect["f1_macro"] == 1.0
    two = classification_scores(np.array(["no", "yes", "yes", "no"]), np.array(["no", "yes", "no", "no"]), pos="yes")
    assert two["f1"] == round(2 / 3, 4) and "f1_macro" in two


def test_balanced_goal_uses_macro_f1_for_several_answers():
    from app.options import GOALS
    from utils import CLASSIFICATION_METRICS
    assert "Macro F1" in CLASSIFICATION_METRICS
    balanced = next(g for g in GOALS["multiclass"] if g["value"] == "balanced")
    assert balanced["sets"]["compare.sort_metric"] == "Macro F1" and "Macro F1" in balanced["help"]


# ---------------------------------------------------------------- ML-3: cross-fitted cut-off check
def test_fast_grid_scores_equal_sklearn():
    from checks import GRID, THRESHOLD_METRICS, _score_at, _scores_on_grid
    rng = np.random.default_rng(0)
    for n, rate in ((300, 0.3), (200, 0.03), (50, 0.5)):
        y = (rng.random(n) < rate).astype(int)
        p = np.clip(0.3 * y + rng.random(n) * 0.7, 0, 1).round(2)              # ties on the grid on purpose
        for m in [m for m in THRESHOLD_METRICS if m != "auto"]:
            fast = _scores_on_grid(m, y, p, GRID)
            slow = np.array([_score_at(m, y, (p >= t).astype(int)) for t in GRID])
            assert np.allclose(fast, slow, atol=1e-9), m


def weak(seed, n=500, skill=0.0, rate=0.3):
    r = np.random.default_rng(seed)
    y = (r.random(n) < rate).astype(int)
    return y, np.clip(rate + skill * (y - rate) + r.normal(0, 0.12, n), 0.01, 0.99)


def test_crossfit_cutoff_rarely_moves_on_noise():
    """No skill: a cut-off can still look better than 50% on the rows that chose it. The old check (re-sampling
    those same rows) moved it in 39 of 60 seeds here; the cross-fitted check must move it in at most ~10%."""
    from checks import choose_cutoff
    moved = sum(choose_cutoff(*weak(seed), metric="MCC", seed=seed)["threshold"] != 0.5 for seed in range(60))
    assert moved <= 6, moved


def test_crossfit_cutoff_moves_when_it_helps():
    """A rare answer (10%) the model can rank, but its chances for real cases sit around 0.3 (typical for rare
    answers): 50% almost never says 'yes', a lower cut-off really helps. It must still move, and the move must
    hold on fresh data from the same process."""
    from checks import _score_at, choose_cutoff
    results = [choose_cutoff(*weak(seed, skill=0.25, rate=0.1), metric="F1", seed=seed) for seed in range(20)]
    assert sum(r["threshold"] < 0.5 for r in results) >= 18
    yf, pf = weak(999, n=20000, skill=0.25, rate=0.1)
    t = results[0]["threshold"]
    assert _score_at("F1", yf, (pf >= t).astype(int)) > _score_at("F1", yf, (pf >= 0.5).astype(int)) + 0.1
    assert all(r["gain_share"] is None or 0 <= r["gain_share"] <= 1 for r in results)


# ---------------------------------------------------------------- VAL-1: data problems, plainly
def test_data_errors():
    from checks import data_errors
    df = pd.DataFrame({"g": ["a", "b", "c"] * 10, "y": ["x"] * 30, "z": [None] * 30, "ok": [0, 1] * 15})
    assert any("only one answer" in e for e in data_errors(df, "y", "classification"))
    assert any("empty" in e for e in data_errors(df, "z", "classification"))
    assert any("3 different values" in e for e in data_errors(df, "ok", "classification", group_column="g", folds=5))
    assert data_errors(df, "ok", "classification", group_column="g", folds=2) == []      # 2 groups left for training
    assert data_errors(df, "ok", "regression") == []


# ---------------------------------------------------------------- ML-4: confidence ranges by group / series
def test_group_bootstrap_is_wider():
    """Rows of one group are right or wrong together (strongly correlated). Re-sampling single rows pretends there
    are 600 independent answers; there are really 30 groups, so the honest range is much wider."""
    from checks import bootstrap_ci
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(30), 20)
    right = np.repeat(rng.random(30) < 0.7, 20)                     # whole groups right or wrong
    y = np.ones(600, int)
    pred = np.where(right, 1, 0)
    acc = lambda a, b: float((a == b).mean())                        # noqa: E731
    lo_r, hi_r = bootstrap_ci(acc, y, pred)
    lo_g, hi_g = bootstrap_ci(acc, y, pred, groups=groups)
    assert (hi_g - lo_g) > 3 * (hi_r - lo_r)


# ---------------------------------------------------------------- EXAM-3: tiny exams
def test_small_exam_warning():
    from checks import small_exam_warnings
    w = small_exam_warnings(2, {"no": 1, "yes": 1})
    assert len(w) == 1 and "2 rows" in w[0] and "too small to trust" in w[0]
    w = small_exam_warnings(500, {"no": 494, "yes": 6})
    assert len(w) == 1 and "6" in w[0] and "'yes'" in w[0]
    assert small_exam_warnings(500, {"no": 300, "yes": 200}) == []
    assert small_exam_warnings(40) == []                                       # regression / forecast: rows only
    assert small_exam_warnings(12)


# ---------------------------------------------------------------- REL-3: drift flag per row
def drift_schema():
    from checks import feature_schema
    rng = np.random.default_rng(0)
    train = pd.DataFrame({"price": rng.uniform(100, 1000, 500), "plan": rng.choice(["basic", "pro"], 500)})
    return feature_schema(train)


def test_drift_rows_per_row():
    from checks import unusual_rows
    schema = drift_schema()
    batch = pd.DataFrame({"price": [500.0] * 30, "plan": ["pro"] * 30})
    batch.loc[7, "price"] = 1e6                             # one row in another unit
    batch.loc[12, "plan"] = "enterprise"                    # one row with a plan never seen in training
    batch.loc[20, "price"] = np.nan                         # empty is filled, not unusual
    assert list(np.flatnonzero(unusual_rows(batch, schema))) == [7, 12]
    old = [{"name": "price", "kind": "number"}, {"name": "plan", "kind": "text"}]   # schema without stats
    assert not unusual_rows(batch, old).any()


def test_prediction_log_stores_one_flag_per_row(tmp_path):
    """A batch with one unusual row logs exactly one drift flag (it used to mark every row of the batch)."""
    import sqlite3
    from app.serving import Registry, drift_flags
    from utils import predict_frame

    class FakePyCaret:
        @staticmethod
        def predict_model(model, data, verbose=False, **kw):
            return data.assign(prediction_label="yes")
    schema = {"features": drift_schema()}
    rows = [{"price": 500.0, "plan": "pro"}] * 9 + [{"price": 1e6, "plan": "pro"}]
    out, notes = predict_frame(FakePyCaret, None, pd.DataFrame(rows), schema)
    assert notes                                            # the batch still gets its plain-English warning
    db = tmp_path / "automl.db"
    Registry(db, tmp_path).log("churn", "job_1", rows, out, drift_flags(out))
    with sqlite3.connect(db) as c:
        assert [r[0] for r in c.execute("SELECT drift FROM predictions ORDER BY rowid")] == [0] * 9 + [1]
