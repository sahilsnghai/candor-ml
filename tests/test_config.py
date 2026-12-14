"""params validation (src/utils.config_errors)."""
import copy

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
