"""Forecasting (base.task: forecast). Needs the optional extra: uv sync --extra timeseries."""
import copy
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from conftest import ROOT, run_pipeline
from utils import config_errors

BASE = yaml.safe_load((ROOT / "params.yaml").read_text())


def shops(days=160, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for shop, level in (("A", 100), ("B", 40)):
        promo = (rng.random(days) < 0.15).astype(int)
        t = np.arange(days)
        y = level + 10 * np.sin(2 * np.pi * t / 7) + 0.1 * t + 25 * promo + rng.normal(0, 2, days)
        out.append(pd.DataFrame({"date": pd.date_range("2024-01-01", periods=days).astype(str), "shop": shop,
                                 "sales": y.round(1), "promo": promo}))
    return pd.concat(out, ignore_index=True)


def test_forecast_config_validation():
    p = copy.deepcopy(BASE)
    p["base"]["task"] = "forecast"
    p["data"]["target"] = "sales"
    assert any("time_column is required" in e for e in config_errors(p))
    p["forecast"].update(time_column="date", models=["ets", "nope"], horizon=0)
    errs = " ".join(config_errors(p))
    assert "unknown model(s) ['nope']" in errs and "horizon" in errs
    p["forecast"].update(models=["ets", "timesfm3"], horizon=7)
    assert config_errors(p) == []


@pytest.mark.slow
def test_forecast_end_to_end_with_covariate_and_future(tmp_path):
    pytest.importorskip("autogluon.timeseries")
    csv = tmp_path / "shops.csv"
    shops().to_csv(csv, index=False)
    run = tmp_path / "run"
    out = run_pipeline(run, csv, {
        "base": {"task": "forecast"}, "data": {"target": "sales"},
        "forecast": {"time_column": "date", "id_column": "shop", "horizon": 7, "covariates": ["promo"],
                     "models": ["seasonal_naive", "ets", "timesfm3"], "backtest_windows": 1}})
    m, s = out["metrics"], out["summary"]
    assert s["forecast"]["series"] == 2 and s["test_rows"] == 14
    assert m["mae"] < s["baseline_mae"]                     # beats "repeat the last season"
    assert 0.5 <= m["coverage"] <= 1.0
    board = pd.read_csv(run / "reports/model_comparison.csv")
    assert {"TimesFM 3 (Google, zero-shot)", "Exponential smoothing (ETS)"} <= set(board.Model)
    assert (run / "reports/exam_plots/forecast.png").exists()   # drawn from the exam rows (EXAM-1)

    # the future: history + 7 future rows per shop with the planned promo and an empty target
    hist = shops()
    fut = pd.DataFrame([{"date": d, "shop": sh, "sales": np.nan, "promo": int(i % 3 == 0)}
                        for sh in ("A", "B") for i, d in enumerate(pd.date_range("2024-06-09", periods=7).astype(str))])
    pd.concat([hist, fut]).to_csv(run / "future.csv", index=False)
    env = {"PIPELINE_RUN_DIR": str(run), "PYTHONWARNINGS": "ignore", "PATH": "/usr/bin:/bin"}
    cmd = [sys.executable, str(ROOT / "src/predict.py"), "--output", str(run / "f.csv"), "--input"]
    r = subprocess.run(cmd + [str(run / "future.csv")], cwd=run, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    f = pd.read_csv(run / "f.csv")
    assert len(f) == 14 and (f["low"] <= f["prediction"]).all() and (f["prediction"] <= f["high"]).all()
    assert f["timestamp"].min().startswith("2024-06-09")
    # without the future promo values: a clear error
    hist.to_csv(run / "hist.csv", index=False)
    r = subprocess.run(cmd + [str(run / "hist.csv")], cwd=run, env=env, capture_output=True, text=True)
    assert r.returncode == 2 and "promo" in r.stderr


def test_several_id_columns_make_one_series_per_combination():
    from forecasting import prepare
    df = pd.DataFrame({"date": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"], "store": [1, 2, 1, 2],
                       "family": ["BREAD"] * 4, "sales": [1, 2, 3, 4]})
    p = {"data": {"target": "sales"}, "forecast": {"time_column": "date", "id_column": ["store", "family"]}}
    out = prepare(df, p, [])
    assert sorted(out["item_id"].unique()) == ["1 | BREAD", "2 | BREAD"]
    q = copy.deepcopy(BASE)
    q["base"]["task"] = "forecast"
    q["data"]["target"] = "sales"
    q["forecast"].update(time_column="date", id_column=["store", "family"])
    assert config_errors(q) == []
    q["forecast"]["id_column"] = ["store", "sales"]
    assert any("cannot be the target" in e for e in config_errors(q))


def test_frequency_guessed_when_a_few_dates_are_missing():
    from forecasting import guess_freq
    days = pd.date_range("2016-12-01", "2018-01-31", freq="D")
    days = days[~((days.month == 12) & (days.day == 25))]          # closed on Christmas
    long = pd.DataFrame({"item_id": "s", "timestamp": days})
    assert guess_freq(long) == "D"
    months = pd.DataFrame({"item_id": "s", "timestamp": pd.date_range("2020-01-01", periods=24, freq="MS")})
    assert guess_freq(months) == "MS"
    weeks = pd.DataFrame({"item_id": "s", "timestamp": pd.date_range("2024-01-07", periods=30, freq="W-SUN")})
    assert guess_freq(weeks) == "W-SUN"


def test_frequency_finer_than_the_dates_is_refused(tmp_path):
    from forecasting import _step
    assert _step("h") < _step("D") < _step("W") < _step("MS")
    df = shops(60)
    df.to_csv(tmp_path / "s.csv", index=False)
    p = copy.deepcopy(BASE)
    p["base"]["task"] = "forecast"
    p["data"].update(target="sales", raw_path=str(tmp_path / "s.csv"))
    p["forecast"].update(time_column="date", id_column="shop", horizon=7, freq="h", models=["seasonal_naive"])
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(p))
    env = {"PIPELINE_RUN_DIR": str(tmp_path), "PYTHONWARNINGS": "ignore", "PATH": "/usr/bin:/bin"}
    r = subprocess.run([sys.executable, str(ROOT / "src/ingest.py")], cwd=tmp_path, env=env, capture_output=True, text=True)
    if "optional time-series libraries" in r.stderr:
        pytest.skip("timeseries extra not installed")
    assert r.returncode == 1 and "is set to 'h', but your dates are about one per 'D'" in r.stderr


def test_covariate_gaps_never_filled_from_the_future():
    """EXAM-2d: gaps in a known-in-advance column are filled with the LAST known value only. A backward fill would
    copy later (exam-period) values into earlier training rows. Leading gaps become 0, with a note."""
    from forecasting import prepare
    days = pd.date_range("2024-01-01", periods=10).astype(str)
    price = [None, None, 5, None, 6, 6, None, 7, 9, None]
    df = pd.DataFrame({"date": days, "sales": range(10), "price": price})
    notes = []
    out = prepare(df, {"data": {"target": "sales"}, "forecast": {"time_column": "date", "covariates": ["price"]}}, notes)
    assert list(out["price"]) == [0, 0, 5, 5, 6, 6, 6, 7, 9, 9]
    assert any("price" in n and "0" in n for n in notes)


def test_joined_columns_are_past_only_unless_known_in_advance():
    """ML-6: a column joined from another file is only a 'known in advance' input when its join says so;
    otherwise it is used as past-only information (never its future values)."""
    from forecasting import joined_roles
    joined = {"oil": False, "is_holiday": True, "transactions": False}
    bad, past = joined_roles(["onpromotion", "is_holiday", "oil"], joined)
    assert bad == ["oil"] and past == ["transactions"]
    bad, past = joined_roles(["onpromotion", "is_holiday"], joined)
    assert bad == [] and past == ["oil", "transactions"]
    # the settings check catches it already when the join lists its columns
    p = copy.deepcopy(BASE)
    p["base"]["task"] = "forecast"
    p["data"].update(target="sales", joins=[{"path": "oil.csv", "on": ["date"], "columns": ["oil"]},
                                            {"path": "hol.csv", "on": ["date"], "columns": [], "indicator": "is_holiday",
                                             "known_in_advance": True}])
    p["forecast"].update(time_column="date", covariates=["oil", "is_holiday"], models=["ets"])
    errs = " ".join(config_errors(p))
    assert "'oil'" in errs and "known_in_advance" in errs and "is_holiday" not in errs
    p["data"]["joins"][0]["known_in_advance"] = "yes"
    assert any("known_in_advance must be true or false" in e for e in config_errors(p))


def test_mase_is_per_series():
    """ML-5: the same definition AutoGluon uses to pick the winner: each series' error divided by that series' own
    in-sample seasonal error, then averaged. Hand-computed: A = 1/1 = 1.0, B = 10/20 = 0.5 -> 0.75.
    The old pooled scale gave 5.5 / 10.5 = 0.524."""
    from forecasting import per_series_mase
    history = {"A": np.array([1, 2, 3, 4.0]), "B": np.array([10, 30, 10, 30.0])}
    actual = {"A": np.array([5, 6.0]), "B": np.array([10, 30.0])}
    pred = {"A": np.array([5, 8.0]), "B": np.array([20, 20.0])}
    assert per_series_mase(actual, pred, history, season=1) == pytest.approx(0.75)
    history["C"], actual["C"], pred["C"] = np.array([7, 7, 7.0]), np.array([7, 7.0]), np.array([8, 8.0])
    assert per_series_mase(actual, pred, history, season=1) == pytest.approx(0.75)   # constant series: undefined, skipped


# ---------------------------------------------------------------- PRIV-1: no internet when the weights are here
def fake_hf_cache(root, repo):
    folder = root / f"models--{repo.replace('/', '--')}"
    (folder / "refs").mkdir(parents=True)
    (folder / "refs/main").write_text("abc123")
    (folder / "snapshots/abc123").mkdir(parents=True)
    (folder / "snapshots/abc123/config.json").write_text("{}")


def test_every_pretrained_model_names_its_weights():
    from forecasting import MODELS, WEIGHTS, weights_needed
    pretrained = {k for k, (cls, kw, _) in MODELS.items() if "model_path" in kw or cls == "TimesFM3"}
    assert pretrained == set(WEIGHTS)
    assert weights_needed(["ets", "chronos_bolt_tiny", "timesfm3", "chronos_bolt_tiny"]) == [
        "autogluon/chronos-bolt-tiny", "google/timesfm-3.0-pytorch"]


def test_offline_only_when_every_needed_model_is_cached(tmp_path, monkeypatch):
    from forecasting import use_cached_weights
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    fake_hf_cache(tmp_path, "autogluon/chronos-bolt-tiny")
    assert use_cached_weights(["chronos_bolt_tiny", "toto2"]) == ["Datadog/Toto-2.0-313m"]
    assert "HF_HUB_OFFLINE" not in __import__("os").environ      # it must download Toto 2 once
    assert use_cached_weights(["ets", "chronos_bolt_tiny"]) == []
    assert __import__("os").environ["HF_HUB_OFFLINE"] == "1"


@pytest.mark.slow
def test_offline_when_weights_cached(tmp_path):
    """With the weights downloaded, a forecast run (all three stages) sends 0 requests to huggingface.co.
    HF_ENDPOINT points the libraries at a local stand-in that counts every request."""
    pytest.importorskip("autogluon.timeseries")
    import http.server
    import threading
    from forecasting import hf_cached
    if not hf_cached("autogluon/chronos-bolt-tiny"):
        pytest.skip("Chronos-Bolt tiny is not downloaded (python scripts/download_models.py chronos_bolt_tiny)")
    seen = []

    class Hub(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.path)
            self.send_response(503)
            self.end_headers()
        do_HEAD = do_GET

        def log_message(self, *a):
            pass
    hub = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    threading.Thread(target=hub.serve_forever, daemon=True).start()
    csv = tmp_path / "shops.csv"
    shops().to_csv(csv, index=False)
    try:
        run_pipeline(tmp_path / "run", csv, {
            "base": {"task": "forecast"}, "data": {"target": "sales"},
            "forecast": {"time_column": "date", "id_column": "shop", "horizon": 7, "covariates": [],
                         "models": ["seasonal_naive", "chronos_bolt_tiny"], "backtest_windows": 1}},
            env={"HF_ENDPOINT": f"http://127.0.0.1:{hub.server_port}"})
    finally:
        hub.shutdown()
    assert seen == [], f"{len(seen)} requests to the model hub, e.g. {seen[:3]}"


def test_download_script_lists_what_it_would_download(tmp_path):
    """scripts/download_models.py is the one explicit download step (PRIV-1): by default the pretrained models
    in params.yaml, or the ids given; --dry-run only says what and whether it is already downloaded."""
    env = {"PATH": "/usr/bin:/bin", "HF_HUB_CACHE": str(tmp_path)}
    fake_hf_cache(tmp_path, "autogluon/chronos-bolt-small")
    run = lambda *a: subprocess.run([sys.executable, str(ROOT / "scripts/download_models.py"), *a],  # noqa: E731
                                    env=env, capture_output=True, text=True)
    r = run("--dry-run")
    assert r.returncode == 0, r.stderr
    assert "autogluon/chronos-bolt-small: already downloaded" in r.stdout and "timesfm" not in r.stdout
    r = run("--dry-run", "timesfm3")
    assert "google/timesfm-3.0-pytorch: will download" in r.stdout and "non-commercial" in r.stdout   # LIC-1
    r = run("--dry-run", "toto2", "ets")
    assert "Datadog/Toto-2.0-313m" in r.stdout and "chronos" not in r.stdout
    r = run("--dry-run", "nope")
    assert r.returncode == 2 and "unknown model" in r.stderr and "toto2" in r.stderr


# ---------------------------------------------------------------- LIC-1: TimesFM 3 weights are non-commercial
def test_non_commercial_model_is_opt_in_and_flagged():
    """TimesFM 3's weights may only be used for non-commercial, non-production work (Google's license), so it is
    never chosen for you: not in the defaults or presets, labelled in the picker, and warned about in the run."""
    from app import options
    assert "timesfm3" not in BASE["forecast"]["models"]
    form = {f["key"]: f for s in options.all_options()["sections"] for f in s["fields"]}   # as the UI gets it
    assert "timesfm3" not in form["forecast.models"]["default"]
    for preset in options.PRESETS:
        assert "timesfm3" not in (preset["values"].get("forecast.models") or {}).get("forecast", [])
    label = next(m for m in options.FORECAST_MODELS if m["value"] == "timesfm3")
    assert "non-commercial" in (label["label"] + label["help"]).lower()
    from forecasting import license_notes
    assert license_notes(["ets", "chronos_bolt_small"]) == []
    note = " ".join(license_notes(["ets", "timesfm3"]))
    assert "non-commercial" in note and "huggingface.co/google/timesfm-3.0-pytorch" in note
