"""params validation (src/utils.config_errors)."""
import copy

import pytest
import yaml

from conftest import ROOT
from utils import config_errors

BASE = yaml.safe_load((ROOT / "params.yaml").read_text())


def errors_with(**sections):
    p = copy.deepcopy(BASE)
    for sec, vals in sections.items():
        p.setdefault(sec, {}).update(vals)
    return config_errors(p)


def test_default_params_are_valid():
    assert config_errors(copy.deepcopy(BASE)) == []


def test_split_needs_its_column():
    assert any("group_column is required" in e for e in errors_with(data={"split": "group"}))
    assert any("time_column is required" in e for e in errors_with(data={"split": "time"}))
    assert errors_with(data={"split": "time", "time_column": "day"}) == []
    assert any("must be one of" in e for e in errors_with(data={"split": "weird"}))
    assert any("cannot be the target" in e for e in errors_with(data={"split": "group", "group_column": "churn"}))


def test_leakage_and_threshold_options():
    assert any("leakage_check" in e for e in errors_with(data={"leakage_check": "maybe"}))
    assert any("leakage_threshold" in e for e in errors_with(data={"leakage_threshold": 2}))
    assert any("threshold.metric" in e for e in errors_with(threshold={"metric": "F3"}))
    assert any("threshold.value" in e for e in errors_with(threshold={"value": 1.5}))
    assert errors_with(threshold={"value": 0.3, "metric": "F2"}) == []


def test_known_pycaret_bug_combinations_are_blocked():
    errs = errors_with(preprocess={"polynomial_features": True, "feature_selection": True})
    assert any("polynomial_features" in e for e in errs)
    errs = errors_with(preprocess={"polynomial_features": True, "remove_outliers": True})
    assert any("remove_outliers" in e for e in errs)


def test_metric_must_match_task():
    assert any("not valid for classification" in e for e in errors_with(compare={"sort_metric": "MAE"}))


def test_new_params_v03():
    assert any("free_text" in e for e in errors_with(data={"free_text": "maybe"}))
    assert any("sample_rows" in e for e in errors_with(data={"sample_rows": 10}))
    assert any("sample_rows" in e for e in errors_with(data={"sample_rows": 0.5}))
    assert errors_with(data={"sample_rows": 20000, "free_text": "use"}) == []
    assert any("top_n" in e for e in errors_with(tune={"top_n": 0}))
    assert any("time_limit" in e for e in errors_with(tune={"time_limit": -1}))
    assert errors_with(tune={"top_n": 3, "time_limit": 0.5}) == []


def test_sensitive_columns_validation():
    assert errors_with(data={"sensitive_columns": ["gender"]}) == []
    assert any("sensitive_columns" in e for e in errors_with(data={"sensitive_columns": "gender"}))
    assert any("target" in e for e in errors_with(data={"sensitive_columns": ["churn"]}))


def test_unknown_model_ids_refused():
    """VAL-1: one wrong id next to good ones used to be skipped with a note in the log only."""
    p = copy.deepcopy(BASE)
    p["compare"]["models"] = ["lr", "rf2"]
    errs = " ".join(config_errors(p))
    assert "rf2" in errs and "'rf'" in errs                       # names the wrong id and lists the valid ones
    p["compare"]["models"] = ["lr", "gbr"]                         # a regression id in a classification run
    assert any("gbr" in e for e in config_errors(p))
    p["base"]["task"], p["compare"]["sort_metric"] = "regression", "MAE"
    assert not any("gbr" in e for e in config_errors(p))
    p["compare"].update(models=None, exclude=["nope"])
    assert any("nope" in e for e in config_errors(p))


def test_no_model_trained_message_names_the_cause():
    from checks import no_model_message
    msg = no_model_message({"lr": "ValueError: Input contains NaN", "rf": "ValueError: Input contains NaN"})
    assert "Check the log above" not in msg and "NaN" in msg and "lr" in msg and "empty" in msg.lower()


@pytest.mark.slow
def test_model_catalog_matches_pycaret():
    import importlib

    import numpy as np
    import pandas as pd
    from model_catalog import MODELS
    for task in ("classification", "regression"):
        pc = importlib.import_module(f"pycaret.{task}")
        pc.setup(pd.DataFrame({"a": np.arange(40.0), "y": [0, 1] * 20}), target="y", session_id=1, verbose=False,
                 html=False)
        assert set(pc.models().index) == set(MODELS[task]), task


def test_lightgbm_typo_refused():
    """VAL-2: LightGBM / XGBoost ignore unknown settings (a typo silently changes nothing); they are refused."""
    p = copy.deepcopy(BASE)
    p["compare"]["model_params"] = {"lightgbm": {"num_leavs": 3000}}
    errs = " ".join(config_errors(p))
    assert "num_leavs" in errs and "num_leaves" in errs                       # names the closest valid one
    p["compare"]["model_params"] = {"lightgbm": {"feature_fraction": 0.8, "min_data_in_leaf": 5, "num_leaves": 31}}
    assert config_errors(p) == []                                              # documented aliases are fine


def test_xgboost_and_catboost_typos_refused():
    """VAL-2, the optional models (uv sync --extra extra-models): skipped where they aren't installed, e.g. CI."""
    pytest.importorskip("xgboost")
    pytest.importorskip("catboost")
    p = copy.deepcopy(BASE)
    p["compare"]["models"] = ["lr", "xgboost", "catboost"]
    p["compare"]["model_params"] = {"xgboost": {"eta": 0.1, "max_depth": 4, "colsample_bytre": 0.5},
                                    "catboost": {"depth": 6, "iteratons": 100}}
    errs = " ".join(config_errors(p))
    assert "'colsample_bytre'" in errs and "'iteratons'" in errs and "setting 'eta'" not in errs


UI_ONLY = {"preprocess.extra"}   # free-form PyCaret options the form merges into preprocess


def test_one_source_of_defaults(make_client):
    """VAL-3: the UI form, params.yaml and the API start from the same values; nothing dataset-specific."""
    from app.options import all_options

    def get(d, key):
        for k in key.split("."):
            if not isinstance(d, dict) or k not in d:
                return KeyError
            d = d[k]
        return d
    fields = [f for s in all_options()["sections"] for f in s["fields"] if "default" in f and f["key"] not in UI_ONLY]
    assert fields
    for f in fields:
        v = get(BASE, f["key"])
        assert v is not KeyError, f"{f['key']} has a UI default but no params.yaml default"
        assert (v or None) == (f["default"] or None), f"{f['key']}: UI {f['default']!r} vs params.yaml {v!r}"
    assert make_client().get("/api/params/default").json() == BASE
    assert BASE["data"]["drop_columns"] == []                                  # no dataset-specific column names
    assert BASE["preprocess"]["numeric_imputation"] == "median"
