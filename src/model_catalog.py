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
