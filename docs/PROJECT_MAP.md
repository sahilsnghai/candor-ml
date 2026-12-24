# Project map

Where everything lives and how the pieces talk to each other. Last checked against the code: 2026-12-14 (v0.5.0 + unreleased).

## Data flow

### Classification / regression (PyCaret)

```
                    params.yaml  (or the UI form → same structure)
                         │
 raw CSV ──► src/ingest.py ──► data/processed/train.csv, test.csv, checks.json, test_groups.csv
 (+ joined     │  write_manifest()   reports/manifest.json (data, joined files, settings, code, versions)
  files)       │  apply_joins()      columns from other files (data.joins)
               │  clean, drop columns (sensitive columns kept aside first)
               │  sample_rows()      optional quick look (data.sample_rows)
               │  split_data()       random | group | time
               │  find_free_text()   on TRAIN rows: drop / keep / pass on as text_features
               │  leakage_report()   on TRAIN rows only
               ▼
            src/train.py ──► models/model.pkl, schema.json (+ joins, feature stats), background.csv,
               │               reports/model_comparison.csv, best_model.json, summary.json, plots/
               │  PyCaret setup()     (groupkfold / timeseries folds; group-aware chart hold-out)
               │  compare (+ slow-model warning) → tune top_n (time_limit) → ensemble → finalize
               │  skill_check()      winner vs the dummy model in CV (no skill: warning, cut-off stays 50%)
               │  choose_cutoff()    best cut-off on out-of-fold TRAIN rows, kept only if it wins on held-out halves (crossfit_gain_share)
               ▼
            src/evaluate.py ──► reports/metrics.json, test_predictions.csv, summary.json (+ test_ci, fairness, test_drift)
               │  predict_frame()    re-join + column check + drift notes + saved cut-off
               │  bootstrap_ci()     95% ranges
               │  group_report()     per group of data.sensitive_columns (test_groups.csv)
               │  exam_print()       exam details → reports/exam_log.txt (not the shared log: exam lock)
               │  log_to_mlflow()    only with mlflow_uri
               ▼
            src/predict.py  (new data, outside the DVC pipeline; --explain → explain.py reasons, optional SHAP)
```

### Forecasts (`base.task: forecast`, AutoGluon, optional extra `timeseries`)

The same three stage scripts hand over to `src/forecasting.py` at the top, and write the same report files.

```
 raw CSV ──► ingest.py → forecasting.ingest()
 (+ joined     │  apply_joins() → prepare(): one row per series per time step, duplicates aggregated,
  files)       │                 covariate gaps filled forward per series (leading gaps → 0)
               │  frequency: forecast.freq, else AutoGluon's check, else guess_freq() (most common step);
               │             a chosen freq finer than the dates is refused (_step)
               │  gaps filled; short series dropped; loud warnings (mass merging, > 30% empty, early-ending series)
               │  exam = last `horizon` steps of every series → data/processed/train.csv, test.csv, checks.json
               ▼
            train.py → forecasting.train()
               │  TimeSeriesPredictor.fit: race of forecast.models on backtest windows inside TRAIN
               │  (TimesFM 3 = forecast_models.TimesFM3Model, batches of 32, last 1,024 steps), weighted ensemble
               │  → models/forecaster/, schema.json (+ joins), model_comparison.csv, summary.json
               ▼
            evaluate.py → forecasting.evaluate()
               │  forecast the exam from train (+ known covariates) → MAE, RMSE, MAPE, MASE, RMSLE, coverage,
               │  "repeat the last season" baseline, plots/forecast.png, test_predictions.csv
               ▼
            predict.py → forecasting.predict_future(): history (+ future rows with covariates) → next `horizon` steps
```

### Web API

The API runs **the same three scripts**, each job in its own folder `storage/runs/<job_id>/`. The scripts find that folder through `PIPELINE_RUN_DIR` (`utils.ROOT`). Each stage runs as its own process group: it appends to `log.txt` and writes its exit code to `.exit_<stage>`. `JobManager._watch` tails the log, so a stage keeps running through a server restart or `--reload` and the next server adopts it.

## Files

### Root
| File | Purpose |
|---|---|
| `configuration.json` | Runtime settings of the server / scripts (copy of `configuration.example.json`, git-ignored): storage and data folders, host, port, limits, users file. Read by `src/settings.py` |
| `params.yaml` | The only ML-settings file a CLI user edits. Sections: `base`, `data` (incl. `joins`), `preprocess`, `compare`, `tune`, `ensemble`, `threshold`, `forecast`, `reports` |
| `dvc.yaml` | Stage definitions: deps, params, outs (train outputs the whole `models/` folder; list joined files under ingest `deps` yourself) |
| `pyproject.toml` / `uv.lock` | Python 3.11, pinned PyCaret stack. Extras: `timeseries` (AutoGluon 1.6, TimesFM 3, PyTorch), `shap` (0.44), `tracking` (mlflow-skinny), `extra-models` (xgboost, catboost). Dev group: pytest, httpx, playwright. Pytest config (markers `slow`, `bench`, `ui`; `pythonpath = [".", "src"]`) |
| `requirements.txt` | Runtime deps for plain pip (base only) |
| `run.sh` | `uv run python -m app.serve` (passes extra options on) |
| `README.md` | User guide: setup, every parameter, API, troubleshooting, tests |
| `CLAUDE.md` | Points AI assistants to `docs/CLAUDE.md` |

### `src/`: pipeline (no web code)
| File | Purpose | Key functions |
|---|---|---|
| `settings.py` | Runtime settings: defaults < `configuration.json` (or `AUTOML_CONFIG`) < `AUTOML_<KEY>` env vars; validates keys and types | `load`, `DEFAULTS`, `SettingsError` |
| `utils.py` | Paths, params loading + validation, progress lines, shared prediction, run record | `ROOT`, `load_params`, `config_errors`, `progress`, `pycaret_module`, `load_schema`, `predict_frame`, `rejoin`, `resolved_joins`, `explain_frame`, `write_manifest`, `log_to_mlflow` |
| `checks.py` | Safety checks and data helpers, **no PyCaret import** (fast, unit-tested) | `parse_time` (mixed formats), `read_dates` (stops above 5% unreadable), `split_data`, `sample_rows`, `find_free_text`, `leakage_report`, `best_threshold`, `choose_cutoff`, `crossfit_gain_share`, `skill_check`, `classification_scores`, `resolve_threshold_metric`, `feature_schema`, `check_columns`, `drift_report`, `bootstrap_ci`, `data_quality`, `group_report`, `apply_joins`, `join_errors`, `normalize_joins` |
| `ingest.py` | Stage 1 | manifest, joins, cleaning, sample, free text, split, leakage check → `checks.json` |
| `train.py` | Stage 2 | setup (+ PyCaret workarounds), compare (+ slow-model warning), tune top N, ensemble, finalize, cut-off, schema (+ joins), background rows, plots |
| `evaluate.py` | Stage 3 | test scores, cut-off vs 50%, confidence ranges, fairness, test drift, MLflow |
| `predict.py` | CLI prediction on new data | exit code 2 + `ERROR:` line on column problems; `--explain [N]`, `--explain-method auto/shap/swap`; forecasts → `predict_future` |
| `explain.py` | Per-row reasons, **no PyCaret import** | `explain_rows` (column swap), `reason_text`, `is_tree_model`, `shap_rows` (optional exact SHAP) |
| `forecasting.py` | Forecast task (AutoGluon imported inside functions only) | `MODELS` (30 models), `config_errors`, `prepare`, `id_columns`, `guess_freq`, `_step`, `ingest`, `hyperparameters`, `friendly`, `train`, `evaluate`, `plot`, `predict_future` |
| `forecast_models.py` | TimesFM 3 as an AutoGluon model (imports AutoGluon + timesfm) | `TimesFM3Model`, `forecaster()` |
| `model_catalog.py` | Every PyCaret 3.3 model id per task (no PyCaret import), checked by `config_errors` | `MODELS`, `model_errors` |
| `storage_cleanup.py` | Delete old finished runs / unused datasets | `cleanup(storage, days, dry_run)` |

### `app/`: FastAPI server + UI
| File | Purpose |
|---|---|
| `main.py` | All endpoints. Sections: settings → user / role / ownership middleware → datasets (upload, profile with `looks_like_date`, `guess_target`, `/checks` = leakage + data report) → params (`resolve_joins`, merge, validate, YAML) → `JobManager` (claims jobs from the SQLite store; `_launch` starts a stage writing to `log.txt`, `_watch` tails it, `_heartbeat`, adoption after restarts) → results (exam lock, `reproduction`), plots, model + zip bundle (PyCaret or forecaster) → predict (CSV, `predict-rows`) → registry / models in use / feedback / monitor → compare → help, health, cleanup → static UI (script URLs versioned with `?v=`) |
| `serve.py` | Launcher `python -m app.serve [--model-server] [--host] [--insecure]`: settings from `configuration.json`, refuses a network address without login; `is_local()` used by the servers' request check |
| `jobstore.py` | SQLite job state shared by all workers: atomic claim with a global limit, heartbeat, requeue of dead workers' jobs, adoption of still-running stages | `JobStore`, `worker_alive`, `kill_orphan` |
| `users.py` | Accounts, hashed tokens, roles, ownership rules | `Users`, `can_see`, `can_change` |
| `serving.py` | Registry, prediction log, feedback, monitoring, per-process model cache with one lock per model | `Registry`, `ModelCache`, `live_quality`, `monitor_report`, `drift_flag`, `rows_response` |
| `model_server.py` | Separate prediction-only server for models in use | `POST /predict/{name}`, `GET /health` |
| `options.py` | Every UI field with help text, choices, presets, goals ("What matters most?"), forecast models and metrics, result explanations, per-model setting specs. **The UI form is generated from this**, so add new params here. |
| `static/index.html` | Shell: top bar (New run, Compare, Models in use, Help, API docs, logged-in user), runs sidebar, main view |
| `static/js/*.js` | UI as plain scripts sharing one global scope, loaded in order: `core` (state, helpers, API, presets, sidebar), `form` (new run, guided mode, target card, data report, goals, join editor, column pickers), `side` (side panel, slow-model warning, start), `job` (progress, results, reproduce / put in use, predict), `compare`, `registry` (models in use), `help` (renders docs/HELP.md from `GET /api/help`), `main` (router: `#/new`, `#/job/<id>`, `#/compare/<ids>`, `#/registry/<name>`, `#/help`) |
| `static/style.css` | Styles |

### `tests/`
| File | What it covers | Speed |
|---|---|---|
| `conftest.py` | `churn_like()` synthetic data, `run_pipeline()` helper; PyCaret log to /dev/null | — |
| `test_checks.py` | split, leakage, cut-off, column check, bootstrap | fast |
| `test_checks_v03.py` | sampling, free text, schema stats, drift, cut-off range and reliability | fast |
| `test_checks_v04.py` | data report, fairness report, per-row reasons | fast |
| `test_config.py` | params validation, PyCaret-bug guards | fast |
| `test_api.py` | token, CORS, upload limit, target guess, leakage endpoint, validation, cleanup, model zip, exam lock + CV ranking, data report, users / roles / ownership, registry rules, joins by dataset id | fast |
| `test_joins.py` | join rules (duplicates, where, indicator, fill, prefix / clash, `on:` in YAML, `columns: []`), validation, classification run + prediction re-join, forecast with joined holidays / prices, wrong-series warnings | fast + slow |
| `test_forecast.py` | forecast validation, several series columns, frequency guess with missing dates, frequency finer than the dates refused; end-to-end with TimesFM 3, a covariate, future rows | fast + slow |
| `test_jobstore.py` | claim limit, dead-worker requeue, attempts, import; real resume after a "crash"; training survives a killed server and is adopted | fast + slow |
| `test_pipeline.py` | real ingest → train → evaluate: cut-off, leak drop, predict column check, group split (+ chart hold-out), time-split regression, top-N tuning with time limit, free text drop/use, drift on predict, fairness + reasons, SHAP vs swap | slow |
| `test_serving.py` | promote → predict (main + model server) → feedback → monitor; reproduce + MLflow | slow |
| `test_ui.py` | headless Chromium: guided run upload → results, forecast form, join editor + exclusive pickers, models-in-use page, Help page; fails on JS errors | slow + ui |
| `test_benchmarks.py` | score floors on Titanic / Telco / credit card (`AUTOML_BENCH_DIR`) | slow + bench |

### Other folders
| Folder | Purpose |
|---|---|
| `examples/` | Ready `params.yaml` variants: `01`–`09` (churn, debug, fraud, house, feature engineering, flowers, stack, custom grid, all models), `store_sales.yaml`, `store_sales_joined.yaml` (Kaggle Store Sales, with holidays + oil joined) |
| `scripts/` | `make_sample_data.py` (practice CSVs into `data/raw/`), `cleanup_storage.py`, `users.py` (accounts) |
| `docs/` | This documentation set (index: [README.md](README.md)) |
| `storage/` | UI/API data (git- and DVC-ignored): `logs/` (unexpected server errors with tracebacks), `automl.db` (jobs, registry, prediction log), `users.json`, `pycaret.log`, `datasets/<id>/{data.csv,meta.json}`, `runs/<job>/{job.json,params.yaml,log.txt,.exit_<stage>,data/,models/,reports/,predictions/}` |
| `data/raw/` | Your CSV files (tracked by DVC), e.g. `data/raw/store-sales/` (Kaggle zip contents + `store_sales_future.csv` = train + test days with empty sales) |
| `data/processed/`, `models/`, `reports/` | CLI/DVC outputs (created by `dvc repro` or the stage scripts) |

## API at a glance

| Area | Routes |
|---|---|
| System | `POST /api/auth` (sets the HttpOnly login cookie), `POST /api/logout`, `GET /api/me`, `GET /api/health`, `GET /api/help`, `POST /api/storage/cleanup` (admin) |
| Datasets | `POST/GET /api/datasets`, `GET/DELETE /api/datasets/{id}`, `GET /api/datasets/{id}/checks` |
| Settings | `GET /api/options`, `GET /api/params/default`, `POST /api/params/validate`, `POST /api/params/to-yaml`, `POST /api/params/from-yaml` |
| Jobs | `POST /api/train`, `GET /api/jobs`, `GET/DELETE /api/jobs/{id}`, `.../logs`, `.../results`, `.../params`, `.../plots/{file}`, `.../model`, `.../bundle`, `.../schema`, `.../predictions/{file}`, `POST .../cancel`, `.../reproduce`, `.../unlock-test`, `.../predict`, `.../predict-rows` |
| Models in use | `GET /api/registry`, `POST /api/registry/{name}/promote`, `.../retire`, `POST/DELETE .../feedback-key`, `POST /api/models/{name}/predict-rows`, `.../feedback`, `GET .../monitor` |
| Compare | `GET /api/compare?ids=` |
| Model server | `POST /predict/{name}`, `GET /health` (separate app: `app.model_server`) |

## Contracts between pieces

| Contract | Producer → consumer | Shape |
|---|---|---|
| `@@PROGRESS <pct> <message>` lines | stage scripts → `runs/<job>/log.txt` → `JobManager._watch` | progress bar in the UI; hidden by `GET .../logs` |
| `runs/<job>/log.txt`, `runs/<job>/.exit_<stage>` | stage process → JobManager (`_watch`) | the stage appends its output to log.txt and writes its exit code to `.exit_<stage>`; a restarted server adopts a still-running stage from these |
| `data/processed/checks.json` | ingest → train (copied into `summary.json.data_checks`) | PyCaret: `{split, split_notes (also join / sample / free-text notes), leakage[], suspicious_columns, dropped_columns, free_text[], free_text_action, text_features[]}`. Forecast: `{task, split: time, freq, horizon, series, past_covariates, rows, train_end, split_notes, warnings[]}` |
| `models/schema.json` | train → evaluate, predict, API, zip bundle | PyCaret: `{task, target, joins:[{path (absolute), on, ...}], dayfirst, features:[{name, kind, missing_share, min?, max?, median?, p01?, p99?, n_values?, values?}], threshold, positive_label?}`. Forecast: `{task: forecast, target, time_column, id_column (str or list), covariates, past_covariates, freq, horizon, joins, dayfirst}` |
| `reports/summary.json` | train + evaluate → API/UI | winner (+ `changed_by_tuning`), skill {beats_dummy, dummy CV scores} + skill_warnings (ML-1), exam_warnings (test rows), stages (CV scores), fairness[], tuning[] (before/after/kept per model), notes, warnings, data_checks, threshold (+ good_range, gain_share), test_ci, threshold_used, test_scores_at_50pct, test_drift, class facts; forecasts: forecast{horizon, freq, series, models, covariates, backtest_windows}, baseline_mae, interval |
| `data/processed/test_groups.csv` | ingest → evaluate | the `sensitive_columns` of the test rows, same row order as `test.csv` (kept even when they are in `drop_columns`) |
| `models/background.csv` | train → `utils.explain_frame` | up to 100 training rows (features only) that reasons compare against |
| `models/forecaster/` | forecast train → evaluate, predict, zip | AutoGluon `TimeSeriesPredictor` directory (needs `forecast_models.py` importable when TimesFM 3 is in it) |
| `data.joins` entries | user / UI → API `resolve_joins` → ingest, schema | `{path or dataset_id, on, columns?, where?, duplicates?, indicator?, fill?, prefix?, how?, known_in_advance?}` (forecasts: only known-in-advance joins may feed `covariates`; others become `past_covariates`); the API turns `ds_...` ids into file paths (ownership-checked); YAML's `on` → `True` is fixed by `normalize_joins` |
| job `test_locked` | API `train` / `unlock-test` → `read_results`, `list_jobs`, `compare`, plots, `exam-log`, `reproduction`, monitor | hides `metrics.json`, test examples, `reports/exam_plots/`, `reports/exam_log.txt` and `summary` keys in `TEST_ONLY_SUMMARY_KEYS` ∪ `summary.exam_keys` (`hide_exam`) |
| `reports/exam_log.txt`, `reports/exam_plots/` | evaluate (`utils.exam_print`, forecast plot) → `GET .../exam-log`, `.../plots/` after unlock | the exam's human-readable output and charts, kept out of `log.txt` (CLI also prints them) |
| `summary.exam_keys` | evaluate → API | names of every summary key computed from the test rows (`EXAM_KEYS` in evaluate.py, `[baseline_mae, test_ci]` for forecasts) |
| `reports/manifest.json` | ingest → API (`reproduction`), MLflow | `{created_at, data{path, sha256, bytes}, joined_files{path: sha256}, params_sha256, code_sha256, versions{}}` |
| `storage/automl.db` | API workers, model server | tables `jobs(job_id, status, worker, heartbeat, attempts, data json incl. stages_done, proc_pid, adopt, owner, reproduces)`, `registry(name, version, job_id, status, promoted_by, promoted_at, note)`, `registry_owner(name, owner, since)` (first promoter owns the name), `feedback_keys(name, key_sha256, created_by, created_at)`, `predictions(id, name, job_id, ts, day, row, prediction, score, drift, actual)` |
| `storage/users.json` | `scripts/users.py` → API, model server | `[{name, role, token_sha256}]` |
| `note: ...` lines on stdout | `predict.py` → CSV predict endpoint (`notes`) | column notes, join notes and drift warnings |
| `app/options.py` field keys | options → UI → params | dotted paths into `params.yaml` (`data.split`, `forecast.covariates`…); section `tasks` limit where they show; `exclude` keeps two column pickers apart |
| Positive class | train, evaluate, checks | the **alphabetically last** label (matches PyCaret's label encoding, so `predict_proba[:, 1]` is the positive class) |
