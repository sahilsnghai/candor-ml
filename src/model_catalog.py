"""
Every model id PyCaret 3.3 knows, per task, so settings can be checked BEFORE training (no PyCaret import).
If the PyCaret pin changes, refresh it from pycaret.<task>.models() (tests/test_config.py compares them).
"""
import importlib.util

MODELS = {
    "classification": {
        "lr": "Logistic Regression", "knn": "K Neighbors", "nb": "Naive Bayes", "dt": "Decision Tree",
        "svm": "SVM - Linear Kernel", "rbfsvm": "SVM - Radial Kernel", "gpc": "Gaussian Process", "mlp": "MLP",
        "ridge": "Ridge", "rf": "Random Forest", "qda": "Quadratic Discriminant Analysis", "ada": "Ada Boost",
        "gbc": "Gradient Boosting", "lda": "Linear Discriminant Analysis", "et": "Extra Trees",
        "xgboost": "Extreme Gradient Boosting", "lightgbm": "LightGBM", "catboost": "CatBoost", "dummy": "Dummy",
    },
    "regression": {
        "lr": "Linear Regression", "lasso": "Lasso", "ridge": "Ridge", "en": "Elastic Net",
        "lar": "Least Angle Regression", "llar": "Lasso Least Angle Regression", "omp": "Orthogonal Matching Pursuit",
        "br": "Bayesian Ridge", "ard": "Automatic Relevance Determination", "par": "Passive Aggressive",
        "ransac": "Random Sample Consensus", "tr": "TheilSen", "huber": "Huber", "kr": "Kernel Ridge",
        "svm": "Support Vector Regression", "knn": "K Neighbors", "dt": "Decision Tree", "rf": "Random Forest",
        "et": "Extra Trees", "ada": "AdaBoost", "gbr": "Gradient Boosting", "mlp": "MLP",
        "xgboost": "Extreme Gradient Boosting", "lightgbm": "LightGBM", "catboost": "CatBoost", "dummy": "Dummy",
    },
}
# models that need an optional install: id -> python module
OPTIONAL = {"xgboost": "xgboost", "catboost": "catboost"}


def model_errors(task: str, models, exclude, model_params) -> list:
    """Plain-English problems with compare.models / exclude / model_params for this task (empty = OK)."""
    known = MODELS.get(task)
    if not known:
        return []
    errors = []
    for key, ids in (("compare.models", models), ("compare.exclude", exclude),
                     ("compare.model_params", list((model_params or {}).keys()) if isinstance(model_params, dict) else [])):
        if not isinstance(ids, list):
            continue
        bad = [m for m in ids if m not in known]
        if bad:
            other = [m for m in bad if any(m in MODELS[t] for t in MODELS if t != task)]
            hint = f" ({other} {'is' if len(other) == 1 else 'are'} for the other task)" if other else ""
            errors.append(f"{key}: unknown model id(s) {bad} for {task}{hint}. Valid ids: {sorted(known)}")
    chosen = models if isinstance(models, list) else []
    missing = [m for m in chosen if m in OPTIONAL and importlib.util.find_spec(OPTIONAL[m]) is None]
    if missing:
        errors.append(f"compare.models: {missing} need(s) an extra install: uv sync --extra extra-models "
                      "(or remove them from the list)")
    return errors


# Setting names these libraries accept besides their scikit-learn get_params() names. LightGBM lists its own
# aliases; XGBoost passes unknown names to its booster and only warns that they "are not used", so its booster
# parameters are listed here (https://xgboost.readthedocs.io/en/stable/parameter.html).
XGBOOST_BOOSTER = {
    "eta", "gamma", "min_split_loss", "lambda", "alpha", "max_leaves", "max_bin", "tree_method", "sketch_eps",
    "colsample_bytree", "colsample_bylevel", "colsample_bynode", "subsample", "sampling_method", "seed", "nthread",
    "updater", "refresh_leaf", "process_type", "grow_policy", "num_parallel_tree", "monotone_constraints",
    "interaction_constraints", "max_cat_to_onehot", "max_cat_threshold", "scale_pos_weight", "base_score",
    "eval_metric", "seed_per_iteration", "disable_default_eval_metric", "verbosity", "multi_strategy",
    "max_delta_step", "min_child_weight", "lambda_bias", "device", "objective", "num_class",
}


def _valid_settings(model: str, task: str):
    """All setting names the library accepts for `model`, or None if it isn't one of the free-form ones."""
    import inspect
    if model == "lightgbm":
        import lightgbm
        from lightgbm.basic import _ConfigAliases
        names = set(lightgbm.LGBMClassifier().get_params())
        for canonical, aliases in _ConfigAliases._get_all_param_aliases().items():
            names |= {canonical, *aliases}
        return names
    if model == "xgboost":
        import xgboost
        return set(xgboost.XGBClassifier().get_params()) | XGBOOST_BOOSTER
    if model == "catboost":
        import catboost
        cls = catboost.CatBoostClassifier if task == "classification" else catboost.CatBoostRegressor
        return set(inspect.signature(cls.__init__).parameters) - {"self"}
    return None


def param_errors(task: str, model_params) -> list:
    """VAL-2: unknown setting names for LightGBM / XGBoost / CatBoost (they would be ignored, or fail late).
    Other models are checked against get_params() by train.py, which needs PyCaret's model classes."""
    import difflib
    errors = []
    for model, settings in (model_params or {}).items() if isinstance(model_params, dict) else []:
        if model not in ("lightgbm", "xgboost", "catboost") or not isinstance(settings, dict):
            continue
        if model in OPTIONAL and importlib.util.find_spec(OPTIONAL[model]) is None:
            continue
        valid = _valid_settings(model, task)
        for name in [k for k in settings if k not in valid]:
            close = difflib.get_close_matches(name, valid, n=1)
            hint = f" Did you mean '{close[0]}'?" if close else ""
            errors.append(f"compare.model_params.{model}: unknown setting '{name}'.{hint} "
                          f"Valid settings: {sorted(valid)[:60]}{' ...' if len(valid) > 60 else ''}")
    return errors
