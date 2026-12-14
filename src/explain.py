"""
Per-row explanations: "why did the model say this for this row?"

For each column of a row, the column's value is swapped for values from typical training rows
(the other columns stay as they are) and the prediction is made again. The average change is that
column's effect: "tenure = 2 raised the chance of 'yes' by 18 points".

- works for every model (also blends and stacks), on the ORIGINAL columns (not the encoded ones)
- an approximation: it looks at one column at a time, so effects that only appear when two columns
  change together are split between them or missed
- no PyCaret import: it gets a predict function, so it is fast to test
"""
import numpy as np
import pandas as pd


def explain_rows(score_fn, X: pd.DataFrame, background: pd.DataFrame, top: int = 3,
                 max_batch: int = 50000) -> list:
    """
    score_fn(df) -> 1-D array: the number to explain (chance of the positive class, or the predicted value),
                or 2-D (rows x classes): then each row is explained for the class it is predicted as.
    X: rows to explain (columns in training order). background: typical training rows, same columns.
    Returns one list per row: [{column, value, effect}] for the `top` columns with the biggest effect,
    biggest first. effect > 0 means this value pushed the prediction up.
    """
    cols = list(X.columns)
    bg = background[cols].reset_index(drop=True)
    B, F = len(bg), len(cols)
    base = np.asarray(score_fn(X), dtype=float)
    picked = base.argmax(axis=1) if base.ndim == 2 else None   # multi-class: explain the predicted class
    if picked is not None:
        base = base[np.arange(len(base)), picked]
    out = []
    rows_per_call = max(1, max_batch // max(B * F, 1))
    for start in range(0, len(X), rows_per_call):
        chunk = X.iloc[start:start + rows_per_call]
        n = len(chunk)
        # one big frame, ordered row -> column -> background row: each copy has one column swapped
        big = chunk.iloc[np.repeat(np.arange(n), F * B)].reset_index(drop=True)
        col_idx = np.tile(np.repeat(np.arange(F), B), n)
        bg_idx = np.tile(np.arange(B), n * F)
        for j, c in enumerate(cols):
            m = col_idx == j
            big.loc[m, c] = bg[c].values[bg_idx[m]]
        raw = np.asarray(score_fn(big), dtype=float)
        if picked is not None:
            k = np.repeat(picked[start:start + n], F * B)
            raw = raw[np.arange(len(raw)), k]
        scores = raw.reshape(n, F, B).mean(axis=2)
        for i in range(n):
            effects = base[start + i] - scores[i]
            order = np.argsort(-np.abs(effects))[:top]
            out.append([{"column": cols[j], "value": _plain(chunk.iloc[i][cols[j]]),
                         "effect": round(float(effects[j]), 4)} for j in order if abs(effects[j]) > 1e-9])
    return out


def _plain(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if np.isnan(v) else float(v)
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else v


def reason_text(r: dict, kind: str) -> str:
    """kind: 'chance' (effect in percentage points) or 'value' (effect in the target's unit)."""
    v = r["value"]
    v = f"{v:g}" if isinstance(v, float) else str(v)
    e = r["effect"]
    amount = f"{e * 100:+.0f} pts" if kind == "chance" else f"{e:+.4g}"
    return f"{r['column']} = {v} ({amount})"


# =====================================================================
# Exact SHAP for tree models (optional extra: uv sync --extra shap)
# =====================================================================
def is_tree_model(est) -> bool:
    name = type(est).__name__
    return any(k in name for k in ("Forest", "Tree", "LGBM", "XGB", "CatBoost", "GradientBoosting", "Boost"))


def shap_rows(pipeline, X: pd.DataFrame, background: pd.DataFrame, task: str, top: int = 3) -> list:
    """
    SHAP values of the final tree model (interventional, in chance / value units), computed on the
    cleaned + encoded columns and added back up per ORIGINAL column (e.g. all one-hot parts of 'contract').
    Raises ImportError / ValueError when not possible; the caller then uses explain_rows().
    """
    import shap
    est = pipeline.steps[-1][1]
    if not is_tree_model(est):
        raise ValueError(f"{type(est).__name__} is not a tree model")
    prep = pipeline[:-1]
    Xt, Bt = prep.transform(X), prep.transform(background)
    output = "raw" if task == "regression" else "probability"
    explainer = shap.TreeExplainer(est, data=Bt, model_output=output, feature_perturbation="interventional")
    sv = explainer.shap_values(Xt, check_additivity=False)
    if isinstance(sv, list):                         # one array per class
        if len(sv) == 2:
            sv = sv[1]                               # two classes: the positive one
        else:
            pick = np.asarray(est.predict_proba(Xt)).argmax(axis=1)
            sv = np.stack([sv[k][i] for i, k in enumerate(pick)])
    elif sv.ndim == 3:                               # (rows, columns, classes)
        sv = sv[:, :, 1] if sv.shape[2] == 2 else sv[np.arange(len(sv)), :, np.asarray(est.predict_proba(Xt)).argmax(1)]
    cols = list(X.columns)
    owner = []                                       # encoded column -> original column (longest name match)
    for c in Xt.columns:
        match = [o for o in cols if c == o or str(c).startswith(f"{o}_")]
        owner.append(max(match, key=len) if match else None)
    out = []
    for i in range(len(X)):
        eff = {}
        for j, o in enumerate(owner):
            if o is not None:
                eff[o] = eff.get(o, 0.0) + float(sv[i, j])
        order = sorted(eff, key=lambda k: -abs(eff[k]))[:top]
        out.append([{"column": k, "value": _plain(X.iloc[i][k]), "effect": round(eff[k], 4)}
                    for k in order if abs(eff[k]) > 1e-9])
    return out
