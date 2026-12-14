# Features

What the project can do today, and what is planned. For how to use each option see the main [README](../README.md); for open problems see [ISSUES.md](ISSUES.md).

## Core pipeline (CLI + DVC)

| Feature | Where | Notes |
|---|---|---|
| One config file for everything | `params.yaml` | Validated before any work starts, with plain-English errors (`utils.config_errors`) |
| 3 reproducible stages | `dvc.yaml`: ingest → train → evaluate | DVC re-runs only what changed; `dvc exp` for experiments |
| Classification (binary + multi-class) and regression | `base.task` | |
| **Time-series forecasting** | `base.task: forecast`, `forecast:` | 30 models raced on backtests: statistics, intermittent demand, LightGBM, neural nets, and zero-shot Chronos-Bolt / Chronos-2 (Amazon), Toto 2 (Datadog), TimesFM 3 (Google). Covariates, several series columns (e.g. store + product), frequency detection that tolerates missing dates, 80% ranges, RMSLE, future forecasts. Extra: `timeseries` |
| **Run record + reproduce** | `reports/manifest.json`, `/reproduce` | Data / settings / code fingerprints and versions; reproduced runs report whether scores match |
| Optional MLflow logging | `AUTOML_MLFLOW_URI` | Settings, test scores, files per run. Extra: `tracking` |
| **Join other files** | `data.joins`, `checks.apply_joins` | Columns from other CSVs by key (holidays, prices, store details), with filters, duplicate rules, 1/0 indicators, gap filling; re-joined at prediction time |
| Cleaning | `ingest.py` | Duplicate removal (on the original rows), drop columns, drop rows without a target |
| **Quick look on a sample** | `data.sample_rows`, `checks.sample_rows` | Keeps class balance, whole groups and time order |
| **Fairness report** | `data.sensitive_columns`, `checks.group_report` | Test scores per group, four-fifths and recall-gap warnings; works for columns that aren't model inputs |
| **Free-text detection** | `data.free_text`, `checks.find_free_text` | Sentence columns are dropped (default), turned into word counts (TF-IDF), or kept |
| **Random / group / time split** | `data.split`, `checks.split_data` | Group: a group is never in both train and test, and CV folds use `groupkfold`. Time: train on the past, test on the newest rows, and CV uses `timeseries`. The group/time column is not a model input. |
| **Leakage check** | `data.leakage_check`, `checks.leakage_report` | Out-of-fold stand-alone score per column (AUC / R²), on train rows only; `warn` or `drop` |
| Preprocessing | `preprocess:` (passed straight to PyCaret `setup()`) | Imputation, encoding, scaling, transformation, outliers, multicollinearity, polynomial features, feature selection, PCA, imbalance fixes |
| Model race | `compare:` | Any PyCaret model ids, fixed per-model settings, live leaderboard, time budget; **warning for slow models on big data** |
| Tuning | `tune:` | scikit-learn or Optuna search, custom grids; settings you fix are kept out of the search; **top N models** (`top_n`), the best after tuning wins; **time limit** (`time_limit`) |
| Group-aware chart hold-out | `train.py` | With `split: group`, PyCaret's 30% chart hold-out is also picked by group |
| Ensembles | `ensemble:` | blend, stack, bagging, boosting; keeps the single model if it's better |
| **Yes/no cut-off optimization** | `threshold:`, `checks.best_threshold` | Two-class only; out-of-fold on training rows; F1 / F2 / F0.5 / MCC / Kappa / Accuracy / Balanced Accuracy; or a fixed value. Only moves off 50% when the gain is reliable (`good_range`, `gain_share`) |
| Test-set scores | `evaluate.py` → `reports/metrics.json` | Positive-class precision/recall/F1 for two-class problems |
| **95% confidence ranges** | `checks.bootstrap_ci` → `summary.json` `test_ci` | Bootstrap over test rows |
| Charts | `reports.plots` | Any PyCaret plot; unavailable ones are skipped |
| **Model schema** | `models/schema.json` | Columns, types, normal values (range / categories), positive label, cut-off |
| Batch prediction | `src/predict.py` | **Column check** first: clear error on missing columns or text in number columns; then **drift warnings** (out-of-range numbers, unseen categories, emptier columns) |
| Test-set drift | `evaluate.py` → `summary.json` `test_drift` | Do the exam rows look like the training rows? |
| **Why this prediction** | `src/explain.py`, `predict.py --explain` | Top 3 reasons per row in the original columns, any model; exact SHAP for tree models with the `shap` extra |

## Web UI + REST API

| Feature | Notes |
|---|---|
| **Help page** | The beginner's guide (`docs/HELP.md`) in the UI: words, options, models, scores, tuning, 19 examples, 6 Kaggle datasets |
| **Guided mode** | 4 steps (what to predict, speed, honest-score checks, review); "All options" for experts |
| **Users and roles** | admin / editor / viewer, per-user tokens (hashed), private data per editor |
| **Jobs survive restarts** | SQLite job store, several workers share one queue; a running stage keeps running during a server restart / `--reload` and is adopted; otherwise the job resumes from the unfinished stage |
| **Join editor** | Upload a file to join without replacing your table, pick matching columns, rules for duplicates and gaps |
| **Models in use** | Stable names + prediction URL, versions and roll-back, prediction log, feedback, live monitoring page |
| **Separate model server** | `app.model_server`, multi-worker, per-model locks |
| **Reproduce button** | Same data + settings again; shows whether the scores match |
| CSV upload with column profile | Streamed to disk with a size limit (`AUTOML_MAX_UPLOAD_MB`) |
| **Target guessed from column names** | churn, label, price, survived… then the last non-ID column |
| **Leakage warning before training** | Shown as soon as the target is chosen, with a one-click "ignore these columns" |
| **Data report** | Duplicates, constant / empty columns, extreme values, related columns, answer balance chart |
| **"What matters most?"** | One plain question sets the winner-picking score and the cut-off goal |
| **Exam lock** | Hide exam scores until you pick the final run; runs ranked by CV score; reminder after 3+ exam looks |
| **Explain predictions** | Checkbox in the predict card; `explain` on both predict endpoints |
| Form generated from `app/options.py` | Every option has help text; presets (quick / balanced / best) |
| Split, leakage and cut-off options in the form | "Missing a case is worse / a false alarm is worse" choice for the cut-off |
| YAML / JSON / curl views of the settings | Paste the YAML into `params.yaml` to run with DVC |
| Background jobs with live progress, log, leaderboard | Cancel, delete, "run again with changes" |
| Results page in plain language | Verdict, warnings (imbalance, false alarms), **leak warning**, **cut-off explanation with the 50% comparison**, **confidence ranges** |
| **Compare runs** | Side-by-side scores with ranges, cut-off, leak flags, and every setting that differs |
| Batch prediction (CSV upload) | Same column check and drift warnings as the CLI |
| **Model download as .zip** | `model.pkl` + `schema.json` (cut-off) + `params.yaml` + README with working code |
| Tuning table on the results page | Before/after score for every tuned model, which one was kept |
| **Real-time prediction** | `POST /api/jobs/{id}/predict-rows`, JSON in/out, model cached in memory |
| **Optional access token** | `AUTOML_API_TOKEN`; header `X-API-Key` or cookie; the UI asks once |
| **CORS closed by default** | `AUTOML_CORS_ORIGINS` to allow other sites |
| **Storage cleanup** | `scripts/cleanup_storage.py`, `AUTOML_KEEP_DAYS`, `POST /api/storage/cleanup` (dry run by default) |
| Interactive API docs | `/docs` |

## Quality

| Feature | Notes |
|---|---|
| **Automated tests** | `tests/`: ~60 fast tests (~2 s); end-to-end training, forecasting, serving, resume and 3 headless-browser tests (`-m ui`); 3 Kaggle score floors (`-m bench`) |
| PyCaret bug workarounds | Covered by config validation and tests; see [ARCHIVE.md](ARCHIVE.md) |

## Planned / ideas

Ordered roughly by value. Details and reasoning are in [ISSUES.md](ISSUES.md).

1. Forecasting: categorical and past-only covariates, hierarchies (FC-1)
2. Alerts (e-mail / Slack) from the monitor (E-11)
3. Postgres job store for multi-machine setups (E-9)
4. Single sign-on (E-10)
5. Classification / regression on AutoGluon-Tabular instead of PyCaret (T-1)
