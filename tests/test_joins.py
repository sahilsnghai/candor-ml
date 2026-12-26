"""Joining other files (data.joins): rules, validation, pipeline, prediction, API."""
import copy
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from checks import apply_joins, join_errors
from conftest import ROOT, churn_like, run_pipeline
from utils import config_errors

BASE = yaml.safe_load((ROOT / "params.yaml").read_text())


@pytest.fixture
def files(tmp_path):
    sales = pd.DataFrame({"date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-06"] * 2,
                          "store": [1] * 4 + [2] * 4, "sales": range(8)})
    holidays = pd.DataFrame({"date": ["2024-01-01", "2024-01-01", "2024-01-06", "2024-01-03"],
                             "type": ["Holiday", "Event", "Holiday", "Holiday"],
                             "locale": ["National", "National", "National", "Local"]})
    oil = pd.DataFrame({"date": ["2024-01-01", "2024-01-02", "2024-01-03"], "price": [70.0, None, 72.0]})
    stores = pd.DataFrame({"store": [1, 2], "city": ["Quito", "Guayaquil"], "sales": [9, 9]})
    for name, df in (("holidays", holidays), ("oil", oil), ("stores", stores)):
        df.to_csv(tmp_path / f"{name}.csv", index=False)
    return sales, tmp_path


def test_duplicates_stop_with_a_clear_message_unless_a_rule_is_chosen(files):
    sales, d = files
    with pytest.raises(ValueError, match="2024|extra row"):
        apply_joins(sales, [{"path": "holidays.csv", "on": ["date"]}], base_dir=d)
    out = apply_joins(sales, [{"path": "holidays.csv", "on": "date", "duplicates": "count"}], base_dir=d)
    assert list(out["count"].fillna(0)[:4]) == [2, 0, 1, 1] and len(out) == len(sales)


def test_where_indicator_fill_prefix_and_clash(files):
    sales, d = files
    notes = []
    out = apply_joins(sales, [
        {"path": "holidays.csv", "on": ["date"], "where": {"locale": "national"}, "duplicates": "first",
         "columns": ["type"], "indicator": "is_holiday", "prefix": "holiday_"},
        {"path": "oil.csv", "on": ["date"], "fill": "ffill"},
        {"path": "stores.csv", "on": ["store"]},
    ], base_dir=d, notes=notes)
    assert len(out) == len(sales) and list(out.index) == list(sales.index)
    assert list(out["is_holiday"][:4]) == [1, 0, 0, 1]             # Local holiday on 01-03 filtered out
    assert list(out["holiday_type"][:4].fillna("-")) == ["Holiday", "-", "-", "Holiday"]   # 'first' of two on 01-01
    assert list(out["price"][:4]) == [70.0, 70.0, 72.0, 72.0]      # gaps carry the last known price forward
    assert "stores_sales" in out.columns and (out["sales"] == sales["sales"]).all()   # clash renamed, not overwritten
    assert any("already exist" in n for n in notes)


def test_join_errors_and_missing_columns(files):
    sales, d = files
    assert join_errors([{"path": "x.csv"}]) and join_errors("x") and join_errors([{"path": "x", "on": ["a"], "fill": "?"}])
    assert join_errors([{"path": "x.csv", "on": ["date"], "duplicates": "first"}]) == []
    with pytest.raises(ValueError, match="not found in your table"):
        apply_joins(sales, [{"path": "stores.csv", "on": ["city"]}], base_dir=d)
    p = copy.deepcopy(BASE)
    p["data"]["joins"] = [{"path": "x.csv"}]
    assert any("joins #1" in e for e in config_errors(p))


def test_forecast_rejects_a_column_in_two_roles():
    p = copy.deepcopy(BASE)
    p["base"]["task"] = "forecast"
    p["data"]["target"] = "sales"
    p["forecast"].update(time_column="date", id_column=["store_nbr", "onpromotion"], covariates=["onpromotion"])
    assert any("series column AND a column known in advance" in e for e in config_errors(p))


@pytest.mark.slow
def test_classification_with_a_join_and_prediction_rejoins(tmp_path):
    df = churn_like(1200, seed=3)
    df["plan_id"] = np.where(df["contract"] == "month", "P1", np.where(df["contract"] == "year", "P2", "P3"))
    plans = pd.DataFrame({"plan_id": ["P1", "P2", "P3"], "plan_price": [30, 25, 20], "plan_risk": [0.9, 0.2, 0.1]})
    df.drop(columns=["contract"]).to_csv(tmp_path / "c.csv", index=False)
    plans.to_csv(tmp_path / "plans.csv", index=False)
    run = tmp_path / "run"
    out = run_pipeline(run, tmp_path / "c.csv", {
        "data": {"target": "churn", "drop_columns": ["customer_id"],
                 "joins": [{"path": str(tmp_path / "plans.csv"), "on": ["plan_id"]}]},
        "compare": {"models": ["lr"], "fold": 3}, "tune": {"enabled": False}, "reports": {"plots": []}})
    feats = [f["name"] for f in out["schema"]["features"]]
    assert {"plan_price", "plan_risk"} <= set(feats) and out["schema"]["joins"][0]["path"].endswith("plans.csv")
    assert out["metrics"]["auc"] > 0.7
    new = df.drop(columns=["churn", "contract"]).head(20)              # no plan columns: they are joined again
    new.to_csv(run / "new.csv", index=False)
    env = {"PIPELINE_RUN_DIR": str(run), "PYTHONWARNINGS": "ignore", "PATH": "/usr/bin:/bin"}
    r = subprocess.run([sys.executable, str(ROOT / "src/predict.py"), "--input", str(run / "new.csv"),
                        "--output", str(run / "p.csv")], cwd=run, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert len(pd.read_csv(run / "p.csv")) == 20


@pytest.mark.slow
def test_forecast_with_joined_holidays_and_prices_and_wrong_series_warning(tmp_path):
    pytest.importorskip("autogluon.timeseries")
    rng = np.random.default_rng(0)
    days = pd.date_range("2024-01-01", periods=150)
    hol = days[rng.random(150) < 0.1]
    price = 50 + np.cumsum(rng.normal(0, 1, 150))
    rows = []
    for shop, level in (("A", 100), ("B", 40)):
        y = level + 10 * np.sin(2 * np.pi * np.arange(150) / 7) + 30 * np.isin(days, hol) - 0.5 * price + rng.normal(0, 2, 150)
        rows.append(pd.DataFrame({"date": days.astype(str), "shop": shop, "sales": y.round(1),
                                  "promo": (rng.random(150) < 0.2).astype(int)}))
    pd.concat(rows).to_csv(tmp_path / "s.csv", index=False)
    pd.DataFrame({"date": hol.astype(str), "name": "holiday"}).to_csv(tmp_path / "hol.csv", index=False)
    oil = pd.DataFrame({"date": days.astype(str), "oil": price.round(2)})
    oil[oil.index % 6 != 5].to_csv(tmp_path / "oil.csv", index=False)       # some days missing -> filled
    # holidays are known in advance; oil prices are not (ML-6): oil is past-only information, never its future
    joins = [{"path": str(tmp_path / "hol.csv"), "on": ["date"], "columns": [], "indicator": "is_holiday",
              "known_in_advance": True},
             {"path": str(tmp_path / "oil.csv"), "on": ["date"], "fill": "ffill"}]
    out = run_pipeline(tmp_path / "run", tmp_path / "s.csv", {
        "base": {"task": "forecast"}, "data": {"target": "sales", "joins": joins},
        "forecast": {"time_column": "date", "id_column": "shop", "horizon": 7, "covariates": ["is_holiday"],
                     "models": ["seasonal_naive", "lightgbm", "timesfm3"], "backtest_windows": 1}})
    s = out["summary"]
    assert s["forecast"]["covariates"] == ["is_holiday"] and s["forecast"]["past_covariates"] == ["oil"]
    from forecasting import license_notes   # the run uses timesfm3: its license note is the only warning (LIC-1)
    assert s["warnings"] == license_notes(["timesfm3"]) and out["schema"]["past_covariates"] == ["oil"]
    import autogluon.timeseries as ag
    predictor = ag.TimeSeriesPredictor.load(str(tmp_path / "run/models/forecaster"))
    assert predictor.known_covariates_names == ["is_holiday"]                 # oil never as a known future value
    assert out["metrics"]["mae"] < s["baseline_mae"]
    assert out["schema"]["joins"][0]["indicator"] == "is_holiday"
    checks = json.loads((tmp_path / "run/data/processed/checks.json").read_text())
    assert any("joined hol.csv" in n for n in checks["split_notes"])

    # oil ticked as "known in advance" without its join saying so: stopped before training, plainly
    p = yaml.safe_load((ROOT / "params.yaml").read_text())
    p["base"]["task"] = "forecast"
    p["data"].update(raw_path=str(tmp_path / "s.csv"), target="sales", joins=joins)
    p["forecast"].update(time_column="date", id_column="shop", horizon=7, covariates=["is_holiday", "oil"],
                         models=["seasonal_naive"], backtest_windows=1)
    (tmp_path / "leak").mkdir()
    (tmp_path / "leak/params.yaml").write_text(yaml.safe_dump(p))
    res = subprocess.run([sys.executable, str(ROOT / "src/ingest.py")], cwd=tmp_path / "leak", capture_output=True,
                         text=True, env={"PIPELINE_RUN_DIR": str(tmp_path / "leak"), "PATH": "/usr/bin:/bin"})
    assert res.returncode != 0 and "'oil'" in res.stderr and "known_in_advance" in res.stderr

    # wrong series column (promo instead of shop) -> loud warnings, not silence
    bad = run_pipeline(tmp_path / "bad", tmp_path / "s.csv", {
        "base": {"task": "forecast"}, "data": {"target": "sales"},
        "forecast": {"time_column": "date", "id_column": "promo", "horizon": 7, "models": ["seasonal_naive"],
                     "backtest_windows": 1}})
    w = " ".join(bad["summary"]["warnings"])
    assert "series columns are wrong" in w


def test_unquoted_on_key_in_yaml_works(files):
    sales, d = files
    joins = yaml.safe_load("- path: stores.csv\n  on: [store]\n  columns: [city]\n")
    assert True in joins[0]                                   # YAML read `on` as a boolean
    assert join_errors(joins) == [] and joins[0]["on"] == ["store"]
    assert "city" in apply_joins(sales, yaml.safe_load("- {path: stores.csv, on: store, columns: [city]}"), base_dir=d)


def test_empty_columns_list_brings_only_the_indicator(files):
    sales, d = files
    out = apply_joins(sales, [{"path": "holidays.csv", "on": ["date"], "columns": [], "duplicates": "first",
                               "indicator": "is_holiday"}], base_dir=d)
    assert list(out.columns) == list(sales.columns) + ["is_holiday"]


# ---------------------------------------------------------------- fill: ffill = "last known value as of this date"
def oil_join(tmp_path, oil, **kw):
    oil.to_csv(tmp_path / "oil.csv", index=False)
    return [{"path": str(tmp_path / "oil.csv"), "on": ["date"], "fill": "ffill", **kw}]


def test_ffill_sorts_real_dates_not_text(tmp_path):
    """DATA-2: US-format dates. As text, '1/10/2024' sorts before '1/2/2024', so the old fill gave 1/10 the
    price of 1/2 (2.0). The last known price on or before 10 January is the one from 9 January."""
    oil = pd.DataFrame({"date": ["1/2/2024", "1/9/2024"], "price": [2.0, 9.0]})
    sales = pd.DataFrame({"date": ["1/10/2024", "1/3/2024", "1/9/2024", "1/2/2024"], "sales": [1, 2, 3, 4]})
    out = apply_joins(sales, oil_join(tmp_path, oil))
    assert list(out["price"]) == [9.0, 2.0, 9.0, 2.0]


def test_ffill_leaves_leading_gaps_empty(tmp_path):
    """DATA-2: no backward fill. Days before the first known price stay empty (never a later price), with a note."""
    oil = pd.DataFrame({"date": ["2024-01-05"], "price": [999.0]})
    sales = pd.DataFrame({"date": [f"2024-01-0{d}" for d in range(1, 7)], "sales": range(6)})
    notes = []
    out = apply_joins(sales, oil_join(tmp_path, oil), notes=notes)
    assert out["price"].isna().tolist() == [True] * 4 + [False] * 2 and out["price"].iloc[4] == 999.0
    assert any("before the first known value" in n for n in notes)


def test_ffill_skips_empty_values(tmp_path):
    """oil.csv itself has dates with an empty price: those take the last known price too."""
    oil = pd.DataFrame({"date": ["2024-01-01", "2024-01-02", "2024-01-03"], "price": [70.0, None, 72.0]})
    sales = pd.DataFrame({"date": ["2024-01-02", "2024-01-04", "2024-01-03"], "sales": [1, 2, 3]})
    out = apply_joins(sales, oil_join(tmp_path, oil))
    assert list(out["price"]) == [70.0, 72.0, 72.0]


def test_ffill_per_other_key(tmp_path):
    """Several matching columns: the date orders, the others group (each store its own last known value)."""
    visits = pd.DataFrame({"store": [1, 2, 1], "date": ["2024-01-01", "2024-01-01", "2024-01-03"], "visits": [10, 20, 13]})
    visits.to_csv(tmp_path / "visits.csv", index=False)
    sales = pd.DataFrame({"store": [1, 2, 2, 1], "date": ["2024-01-02", "2024-01-02", "2024-01-04", "2024-01-04"]})
    out = apply_joins(sales, [{"path": str(tmp_path / "visits.csv"), "on": ["store", "date"], "fill": "ffill"}])
    assert list(out["visits"]) == [10, 20, 20, 13]


def test_join_fill_never_uses_table_rows(tmp_path):
    """EXAM-2c: a row's filled value comes from the joined file only, never from other rows of your table, so the
    exam rows can't change what the training rows get: joining the rows one part at a time gives the same values."""
    rng = np.random.default_rng(0)
    oil = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=60, freq="2D").astype(str),
                        "price": rng.normal(70, 5, 60).round(2)})
    days = pd.date_range("2024-01-01", periods=120).astype(str)
    sales = pd.DataFrame({"date": days, "sales": range(120)})
    joins = oil_join(tmp_path, oil)
    whole = apply_joins(sales, joins)["price"]
    # day 97 has no price of its own: the old fill took it from the day before (a training row) or, alone, from later
    train, test = apply_joins(sales.iloc[:97], joins)["price"], apply_joins(sales.iloc[97:], joins)["price"]
    assert list(whole) == list(train) + list(test)


def test_api_refuses_unknown_joined_column_as_known_in_advance(make_client):
    """ML-6 through the API: the join's columns are known from the uploaded file, so the check needs no 'columns:'."""
    from conftest import upload
    c = make_client()
    days = pd.date_range("2024-01-01", periods=60).astype(str)
    main = upload(c, pd.DataFrame({"date": days, "sales": range(60)})).json()["dataset_id"]
    oil = upload(c, pd.DataFrame({"date": days, "oil": np.arange(60.0)})).json()["dataset_id"]
    body = {"dataset_id": main, "params": {
        "base": {"task": "forecast"}, "data": {"target": "sales", "joins": [{"path": oil, "on": ["date"]}]},
        "forecast": {"time_column": "date", "covariates": ["oil"], "models": ["ets"]}}}
    r = c.post("/api/params/validate", json=body)
    assert r.status_code == 422 and "known_in_advance" in r.text and "'oil'" in r.text
    body["params"]["data"]["joins"][0]["known_in_advance"] = True
    assert c.post("/api/params/validate", json=body).status_code == 200
    body["params"]["data"]["joins"][0]["known_in_advance"] = False
    body["params"]["forecast"]["covariates"] = []
    assert c.post("/api/params/validate", json=body).status_code == 200      # past-only: fine
