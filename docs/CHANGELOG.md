# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/). Dates are YYYY-MM-DD.

## [Unreleased]

### Added
- `scripts/doctor.py`: checks the Python version, installed libraries and extras, downloaded forecasting models and
  `configuration.json`, one line each, and says how to fix what is wrong. Exit code 1 when something has to be fixed;
  a missing optional extra is only mentioned.

### Fixed
- Forecast settings offer only numeric columns as values known in advance, including numeric columns from eligible joined files.

## [0.7.0] - 2026-12-28

Try Candor in one click: built-in sample data, a prebuilt Docker image, and a README that shows what it is and how
to run it on the first screen.

### Docs
- README: a 21-second demo GIF (with an MP4) at the top, and real screenshots of the UI (results, new run, model race,
  charts) replace the placeholder image.

### Added
- **Try it with sample data**: on the empty new-run page, one click loads a small built-in table (customer churn,
  house prices, or daily shop sales when forecasting is installed), fills in the column to predict and the Quick test
  preset (plus two charts), and opens "Review and start". API: `GET /api/samples`, `POST /api/samples/{key}` (not for viewers).
  `scripts/make_sample_data.py` also makes `sales.csv`.
- **Prebuilt Docker images** on every version tag: `ghcr.io/sahilsnghai/candor-ml:<version>` and `:latest`
  (classification and regression), `:latest-timeseries` with forecasting, for Intel/AMD and ARM. `docker-compose.yml`
  uses the published image (`build:` is still there, commented out).

### Changed
- README: what Candor is and how to try it (Docker one-liner, uv, sample data) on the first screen, plus an FAQ.
- In Docker, the start-up refusal (no login, no opt-in) prints the exact safe `docker run` command, and the UI's
  login-off banner is an amber note saying it's safe when the port is published on 127.0.0.1 (still red outside
  Docker). `/api/health` has a new `container` field.
- Quick start docs: a minimal Linux needs `libgomp1` (the Linux version of the Mac `libomp` step). Found by following
  the README on a clean Debian container.

- Store Sales numbers now say which models made them: the default models are about 23% better than repeating last
  week (RMSLE 0.457); about 30% (RMSLE 0.409) needs TimesFM 3, which is opt-in and non-commercial (README, HELP 12.5,
  REFERENCE, `examples/store_sales.yaml`).

### Fixed
- A forecast's MASE card said "Not better than repeating the value from one season earlier" even when the verdict
  said the forecast beat "repeat the last season". MASE compares with a one-step guess inside the history; the card
  now says so and points to the verdict's comparison as the fair one. The RMSLE card has a one-line explanation.
- The model race note said "'TT (Sec)' is training time", but the column is called "Time (s)".

## [0.6.0] - 2026-12-26

The project is now **Candor** (package `candor-ml`): "AutoML that tells you the truth about your model". This
release fixes every finding of the 2026-12-14 review (security, exam honesty, data correctness, ML honesty,
validation, reliability, privacy, docs) and prepares the public open-source launch.

### Upgrade notes (breaking changes)
- **Start the server with `python -m app.serve`** (or `./run.sh`). It listens on `127.0.0.1` (this computer only) by
  default; a network address needs login or `--insecure` (SEC-3). Plain `uvicorn` still works, but without login
  requests from other computers are refused.
- **Runtime settings moved to `configuration.json`** (copy `configuration.example.json`); `AUTOML_*` environment
  variables still override it, and `AUTOML_STORAGE` / `AUTOML_MAX_JOBS` still work (CFG-1).
- **Paths in API settings are restricted** to uploaded datasets and `data_dirs` (SEC-1). Admins need
  `allow_any_path_for_admins: true` for other paths. The CLI is unchanged.
- **Changes sent from other web sites are refused**, and the UI's login cookie is set by `POST /api/auth`
  (SEC-4). API clients that send `X-API-Key` are not affected.
- **A model name in use belongs to its first promoter** (SEC-2); real outcomes need the owner, an admin or the
  name's feedback key (`X-Feedback-Key`).
- **Defaults changed:** `numeric_imputation: median` and `drop_columns: []` (VAL-3); `timesfm3` is no longer in the
  forecast defaults or presets (LIC-1, non-commercial license). Runs that relied on the old defaults give
  different results.
- **Joined forecast columns are past-only** unless the join has `known_in_advance: true` (ML-6); a joined column in
  `forecast.covariates` without it is refused.
- **Stricter checks before training:** unknown model ids, misspelt LightGBM / XGBoost / CatBoost settings,
  impossible group splits, one-answer or empty targets stop with a message (VAL-1, VAL-2); more than 5%
  unreadable dates stop the run (DATA-1).
- **The time split cuts between two dates** (DATA-3), so the exam share can differ slightly from `test_size`
  (the real share is reported).
- **Docs moved:** the long README is now `docs/REFERENCE.md`; the README is a short overview. Section numbers are
  unchanged.
- Environment variables keep the `AUTOML_` prefix, and the storage files (`automl.db`) and the login cookie keep their names, so existing setups keep working; the folders `src/` and `app/` keep their names. MLflow runs are logged to experiments named `candor-<target>` (was `automl-<target>`).
- **ID columns are left out by default** (`data.drop_ids`, ML-8): CLI and API runs on tables with an ID column give different (better) results.

### Launch
- **License:** Apache-2.0 (`LICENSE`, `NOTICE`); `docs/THIRD_PARTY.md` lists every dependency and pretrained model
  license, checked at the source.
- **Community files:** `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1), `SECURITY.md`, issue and
  pull request templates.
- **CI** (GitHub Actions, pinned to commit SHAs): ruff + fast tests on Linux and macOS with Python 3.11, a Docker
  build that must refuse to start without login and answer `/api/health` with the opt-in; nightly slow tests,
  Kaggle benchmarks (with `KAGGLE_*` secrets) and optional forecasting jobs.
- **Docker:** slim non-root image with a health check and an `EXTRAS` build arg; `docker-compose.yml` publishes the
  port on `127.0.0.1` only and keeps storage in a named volume.
- **Docs:** short launch README, `docs/REFERENCE.md`, `docs/LIMITATIONS.md` (every known limit, with workarounds),
  `docs/ROADMAP.md` (12 good first issues).
- **Tests:** changing only the exam rows changes no choice (`tests/test_test_rows.py`); the CLI and the API give
  identical results for a classification and a regression run (`tests/test_parity.py`); every link in the public
  docs resolves. Fast suite: 50% → 58% line coverage (`src/` 40% → 49%, `app/` 65% → 71%; stage scripts are
  covered by the slow tests).
- Both servers report the version from `pyproject.toml`. Lint with ruff (classic rule set).

### Review 2026-12-14 fixes
- **CFG-1:** every runtime setting (storage folder, data folders, host, port, upload limit, parallel jobs, users file, CORS, cleanup, model cache, MLflow, default params file) now comes from one file, `configuration.json` (example: `configuration.example.json`; another file via `AUTOML_CONFIG`). `AUTOML_<KEY>` environment variables still override it. Wrong keys or values stop the server with a plain message. Read by the server, the model server, the scripts and MLflow logging (`src/settings.py`).
- **SEC-1 (security):** through the API and UI, `data.raw_path` and `data.joins[].path` are accepted only inside an uploaded dataset the user may see or inside `data_dirs` (`configuration.json`, default `data/`), checked after resolving `../` and symbolic links and before the file is opened, so refusals reveal nothing about the file. Admins need `allow_any_path_for_admins`. A `dataset_id` in a training request is now ownership-checked too (before, an editor could train on another editor's upload by id). The CLI is unchanged.
- **SEC-2 (security):** a model name in use belongs to the person who first promoted it. Only the owner or an admin may promote a new version, roll back or retire it (before, any editor could replace another person's model). Real outcomes (`/feedback`) are accepted only from the owner, an admin, or an app with the name's feedback key (`POST/DELETE /api/registry/{name}/feedback-key`, stored hashed). Existing names are owned by whoever promoted their version 1. The Models in use page shows the owner and manages the key.
- **SEC-3 (security):** the server listens on `127.0.0.1` (this computer only) by default. New launcher `python -m app.serve` (also `run.sh`) reads host / port / workers from `configuration.json` and refuses a network address while login is off, unless `--insecure` / `insecure_network: true`; then it prints a loud warning and the UI shows a red "Not protected" banner. However the server is started, without login (and without the opt-in) requests from other computers get a 403 with a plain explanation (main server and model server).
- **SEC-4 (security):** the review's CSRF guess was half right. With login on, the UI-set cookie was `SameSite=Strict` but readable by scripts and shared between ports of one host; with login **off** (the default) any web page could send a form POST to the server, e.g. `/api/storage/cleanup?dry_run=false`. Now every change (POST, DELETE …) whose `Origin` / `Referer` is not this server or a `cors_origins` site is refused (main server and model server), and the login cookie is set by the server (`POST /api/auth`) as `HttpOnly`, `SameSite=Strict`, `Secure` over HTTPS; new `POST /api/logout`.
- **EXAM-1 (exam honesty):** the exam lock leaked. The run log printed `TEST SCORES`, the per-class report and `FAIRNESS:` lines; the forecast chart (drawn on the exam period) was listed and served; `baseline_mae`, `test_drift`, `test_class_counts`, `positive_rate` and `majority_baseline_accuracy` were not hidden; reproduce score differences and the monitor's exam numbers too. Now exam output goes to `reports/exam_log.txt` (new `GET /api/jobs/{id}/exam-log`, after unlock; "Exam details" on the results page), exam charts to `reports/exam_plots/`, and evaluate lists every test-derived key in `summary.exam_keys`, which the API hides together with the (now complete) `TEST_ONLY_SUMMARY_KEYS`. A test sweeps every route of a real locked run.
- **EXAM-2 (never choose from exam rows), parts a, b, d:** (a) the UI's leak check on the whole file is now labelled a preview, and its button turns on `leakage_check: drop` (the check repeated on the training rows decides) instead of adding the flagged columns to `drop_columns`; (b) free-text columns are detected on the training rows after the split, then removed from both parts; (d) gaps in forecast "known in advance" columns are filled forward only (a backward fill copied exam-period values into training rows); empty values before the first known one become 0, with a note. Part (c), join fill, comes with DATA-2.
- **DATA-2 (joins), also EXAM-2c:** `fill: ffill` sorted the keys as text (US dates got the wrong day's price: 1/10/2024 took the price of 1/2/2024) and then filled backwards (days before the first price got a later price). It also filled from neighbouring rows of your own table, exam rows included. Now it is an "as of" lookup in the joined file: the last non-empty value on or before each row's date, per value of the other matching columns; dates compared as dates; leading gaps stay empty with a note. Prediction gets exactly the same values.
- **DATA-1 (dates):** a column with several date formats silently lost rows (pandas guesses one format from the first value; 200 of 300 rows were dropped in the review). Dates that don't fit the first format are now read again one by one (`format="mixed"`), for the time split, forecasts, join keys and the upload's date detection. If more than 5% of the non-empty dates still can't be read, the run stops with a plain message and 3 examples. New parameter `data.dayfirst` (default `false`) for dates like 03/04/2024. The train stage in `dvc.yaml` now also lists `data.joins` and `data.dayfirst` (they end up in `schema.json`).
- **DATA-3 (time split):** the split could cut inside a date, putting rows of the same day in train and test, so "train is everything before X" was false. It now cuts between two dates (all rows of the cut date go to the test part; one date later if that would leave no training rows), reports the real test share when it differs from `test_size`, and refuses a time column with only one date.
- **ML-6 (forecast honesty):** a column joined from another file (oil prices, transactions) could be ticked as "known in advance", so the exam and the backtests used its real future values. Each join now has `known_in_advance` (default `false`). A joined column in `forecast.covariates` without it is refused before training (settings check, API, ingest), with a plain explanation. Number columns of joins that are not known in advance are passed to the models as **past-only** information (`past_covariates` in `checks.json`, `summary.forecast`, `schema.json`). UI: a "Known in advance" tick box per joined file (forecasts) that asks a clear question first; the "Columns known in advance" picker hides past-only columns. `examples/store_sales_joined.yaml` and HELP Example 19 / 12.5: holidays known in advance, oil past-only. Re-measured: Store Sales with joins RMSLE 0.4102 (published 0.410, unchanged), MAE 66.5 vs 96.5 for "repeat the last season", 11 min 44 s.
- **ML-1 (honesty):** a model with no skill looked fine (a dummy run had its cut-off moved to 0.38, said "yes" to everyone, F1 0.56, no warning). Train now always scores the dummy model in cross-validation (shown in the race only if chosen) and compares the winner with it (`summary.skill`); without a clear win: a red **No real skill** warning (`summary.skill_warnings`, visible while the exam is locked: training rows only) and the cut-off stays at 50%. After the exam: a warning when the exam AUC range includes 0.5, or the model says "yes" to more than 95% of the rows (`summary.exam_warnings`, `test_ci.auc`; hidden while locked).
- **ML-2 (multi-class):** with 3+ answers F1 is weighted by class size, so a model that never predicts a 2% answer still scored 0.97, while the goal said "each answer counts". New `Macro F1` sort metric (CV, `pc.add_metric`) and `f1_macro` exam score (`checks.classification_scores`); the multi-class "Do well on every answer, also the rare ones" goal now picks Macro F1; the leaderboard and results label plain F1 as weighted; HELP Example 4 fixed.
- **ML-3 (cut-off check):** "beats 50% in 9 of 10 re-samples" re-sampled the same out-of-fold rows that chose the cut-off, so it was optimistic (simulation, no skill, MCC: it moved the cut-off in 39 of 60 seeds). Now `checks.choose_cutoff` uses a cross-fitted check (`crossfit_gain_share`): the cut-off is chosen on one random half of the out-of-fold rows and must beat 50% on the other half, both ways, in at least 80% of 100 tries (bar set by simulation: no skill moves in 6 of 60 seeds at 80% vs 39 of 60 before; 90% was too strict for very rare answers: credit-card fraud scored 83%; a rare answer the model can rank still moves every time, and every move held on fresh data in the simulation). All cut-offs are scored at once from confusion counts (`_scores_on_grid`, identical to the sklearn scores, tested), so the 100 searches stay fast. Wording in HELP 5.8, README 6.6b and the UI softened ("a careful check, not a guarantee").
- **VAL-1 (validation):** settings that passed the check and then failed during training are now caught before the job starts, with a message saying what to change: unknown model ids (any of them, checked against a static per-task catalog `src/model_catalog.py`, also in `exclude` and `model_params`; missing optional installs), a group split with fewer training groups than folds, a target with one answer, an all-empty target (`checks.data_errors`: API before the job, ingest on the CLI). "No model could be trained. Check the log above." is replaced by a message that names the cause and the first error (`checks.no_model_message`).
- **DATA-4 (upload):** a header-only CSV gave HTTP 500 ("Out of range float values are not JSON compliant") and left a dataset folder behind. Empty, header-only, binary and one-column files now get a 400 with a plain message saying what to do, and no folder is left after any failed upload, expected or not.
- **DATA-5 (upload profile):** a whole-number column with a different value in every row (more than 20 rows) was marked as an ID and pre-ignored, including real measurements on small files. Now only columns named like an ID (`id`, `*_id`, `uuid`, `email` …) or text columns that differ in every row are.
- **VAL-2 (model settings):** misspelt LightGBM / XGBoost settings (`num_leavs`) were silently ignored. `model_catalog.param_errors` checks them before training against the library's own names plus its documented aliases (LightGBM's full alias table; XGBoost's booster parameters; CatBoost's constructor), with a "did you mean" hint.
- **VAL-3 (defaults):** the UI used `numeric_imputation: median` while `params.yaml` (CLI, API) used `mean`, and the default `drop_columns: [customer_id]` reached API calls that didn't set it. `params.yaml` is now the one source of defaults: `median`, `drop_columns: []`, plus `transform_target: false`; the UI form reads its defaults from it (`options._with_params_defaults`). **Changes results** for CLI/API runs on data with empty number cells (e.g. Titanic's `Age`): Titanic (empty `Age`): AUC 0.8252 → 0.8289, F1 0.7424 → 0.7328, accuracy 0.8101 → 0.8045; Telco and credit card unchanged (no empty numbers).
- **ML-4 (confidence ranges):** the 95% ranges re-sampled single rows, too narrow when rows belong together. `bootstrap_ci(groups=)` now re-samples whole groups for a group split and whole series for forecasts (blocks of √n steps for a single series); `summary.test_ci_method` names the method, shown in the results tooltip.
- **ML-5 (forecast MASE):** the reported MASE pooled one scale over all series, while AutoGluon's MASE (which picks the winner) scales each series by its own in-sample seasonal error, so the two numbers differed. `forecasting.per_series_mase` now uses AutoGluon's definition (tested on a hand-computed example: 0.75, where the pooled formula gave 0.524). HELP 7.3 / the UI explain that MASE compares with that rule in the history, not the exam baseline.
- **EXAM-3 (tiny exams):** 2 exam rows gave AUC 1.0 / F1 0.0 with no warning. Below 30 exam rows, or fewer than 10 rows of the rarer answer, the results now show a warning and "exam too small to trust" next to the likely ranges (`checks.small_exam_warnings`, `summary.exam_small`; exam-derived, so hidden while locked).
- **ML-7 (limits in the UI):** the reasons panel now says whether the reasons are approximate (column swap; install the SHAP extra for exact values on tree models) or exact SHAP values (`reason_method`, now also returned by the CSV predict route). The leak-check areas (upload preview and results) say "a column can leak even if it is not flagged", with a link to the new paragraph in HELP 5.10.
- **REL-1 (model server):** about 1% of requests right after a cold start got a 500 with no traceback. Reproduced with the review's setup (4 workers, 200 parallel requests: errors in 6 of 9 cold starts). Cause, found once errors were logged: PyCaret's `load_model` swaps `sys.stdout` / `sys.stderr` while it checks library versions, so two loads at the same time in one worker failed with "Bad file descriptor"; the same swap had also hidden the tracebacks. `ModelCache` now loads one model at a time per process (and each model once); unexpected errors are logged with their traceback to the real stderr and `storage/logs/model_server.log` / `server.log`, and answered in plain words. After the fix: 1,800 cold requests, 0 errors.
- **REL-2 (server stays responsive):** reading and profiling an uploaded CSV ran on the server's event loop, so a big upload froze every other request (health waited 1.2 s behind a 1.5 s parse in the test). The file prediction upload had the same problem, worse: it waited for `predict.py` (seconds, it loads the model) on the event loop. Both now run in a worker thread; other requests are answered meanwhile.
- **REL-3 (drift per row):** one unusual row marked every row of its batch as "drift" in the prediction log, so the monitor's drift share was inflated. `checks.unusual_rows` flags each row that has a value outside the training range or a category never seen in training (empty values don't count); `predict_frame` returns the flags, and the log stores one per row. The monitor warning now says what the share means.
- **PRIV-1 (no hidden network calls):** forecast runs contacted huggingface.co on every stage (12 requests in the test), even with the weights already downloaded. Stages now switch the Hugging Face libraries to offline mode when every pretrained model they need is in the local cache (0 requests), and say what will be downloaded otherwise. New `scripts/download_models.py`: the explicit download step (models in `params.yaml`, named ones, or `--all`; `--dry-run`). `model_cache_dir` from `configuration.json` now also applies to CLI runs and the script. HELP section 1 says what is downloaded and when.
- **DOC-1:** `examples/store_sales.yaml` (7 models, 90-minute limit, 1 backtest) now matches the published 5-model setup (seasonal naive, ETS, LightGBM, Chronos-Bolt small, TimesFM 3; 2 backtests), the same as `store_sales_joined.yaml` except the joined columns. A test keeps the examples and the published results in step.
- **DOC-2 (published numbers re-run after all fixes):** Titanic accuracy / F1 / AUC 0.8101 / 0.7424 / 0.8252 → 0.8045 / 0.7328 / 0.8289 (VAL-3: empty ages now filled with the median; HELP 12.1 already says so); Telco 0.7608 / 0.6122 / 0.8388, cut-off 0.33, unchanged; credit card 0.9993 / 0.7753 / 0.9557, cut-off 0.11, unchanged; Store Sales RMSLE 0.409 → 0.4095 (same when rounded), still 31% better than repeating the last season, TimesFM 3 still the best single model, 8 min instead of 11; Store Sales with joins 0.410 → 0.4102 (ML-6). Also: the README's examples table pointed at `examples/kaggle/` and `EXPECTED_RESULTS.md`, which never existed; it now points at the Store Sales examples and HELP section 12. A test checks that every example file the docs name exists.
- **DOC-3 (found while testing the new quick start in a fresh clone):** `.gitignore` excluded `dvc.lock`, and DVC refuses to run when its lock file is git-ignored, so the documented `dvc repro` quick start failed in a fresh clone (also in 0.5.0). `dvc.lock` is no longer ignored: commit it, it records the last run's data and settings.
- **ML-8 (found while testing the quick start):** since VAL-3 removed the dataset-specific `drop_columns: [customer_id]` default, CLI and API runs used ID columns as model inputs. A unique ID lets the model memorise the training rows: on the sample churn data the exam AUC fell from 0.80 to 0.56 and F1 to 0.0, without a warning. The pipeline now leaves out ID columns itself (new `data.drop_ids`, default `true`), with the same rule the UI already used to pre-ignore them: named like an ID (`id`, `*_id`, `uuid`, `email`, `phone`, `name`) or a one-word code that differs in every row; decided on the training rows, listed in the results (`checks.id_columns`). Phrases and whole numbers don't count. The rule now lives in one place (`checks.looks_like_id`).
- **LIC-1 (license, found while writing docs/THIRD_PARTY.md):** TimesFM 3's weights are licensed by Google for non-commercial, non-production use only, but `timesfm3` was in the default forecast models and both presets. It is now never chosen for you: removed from `params.yaml`, the form default and the presets; the model picker says "non-commercial use only"; a run that uses it gets a warning with its results and in the log; `scripts/download_models.py` prints the license note. **Changes results** for forecast runs that relied on the defaults (4 models instead of 5). The Store Sales examples keep it (the published scores used it) with a comment. New `docs/THIRD_PARTY.md` lists every dependency and model license.

### Added
- **Join other files** (`data.joins`, `checks.apply_joins`):
  - Bring in columns from other CSVs by matching on shared columns: `where` filter, `duplicates` rule (`error` by default, or first / last / sum / mean / count), 1/0 `indicator`, `fill` (ffill / zero), `prefix`, name-clash protection. The row count is unchanged.
  - Works for classification, regression and forecasts.
  - Prediction joins the same files again (CLI, CSV upload, `predict-rows`, models in use); paths are stored in `models/schema.json`, fingerprints in `reports/manifest.json`.
  - API: uploaded files can be referenced by dataset id.
  - UI: "Add columns from other files" section, with upload-to-join that doesn't replace the main table; joined columns appear in the pickers. `examples/store_sales_joined.yaml` joins national holidays and oil prices.
- **Training survives server restarts and `--reload`:**
  - Each stage writes to `log.txt` and an exit-code file instead of a pipe, so it keeps running when the server dies.
  - The next server adopts it (follows it again) instead of starting the stage over. Adoption doesn't count as an attempt.
  - Progress lines are hidden from the log view.
- **Forecast checks:**
  - A column can't be both a series column and a known-in-advance column (validation, plus mutually exclusive UI pickers).
  - Loud warnings (results page) when > 20% of rows are combined, > 30% of time steps are empty, or series end at different dates; the exam period is reported as a date range.
  - Known-in-advance columns: gaps are filled per series.
- **Beginner's guide** `docs/HELP.md`, also shown in the UI as **Help** (`#/help`, `GET /api/help`, `app/static/js/help.js`): what the tool is, key words, step-by-step use, every option, every model, scores, results page, tuning guide with model settings, 18 worked examples (all 23 YAML blocks pass `config_errors`), 6 Kaggle datasets with settings (Titanic, Telco, credit-card fraud, House Prices, Store Sales, Bike Sharing), problems and fixes.
- Forecasting: `forecast.id_column` can be a list (one series per combination, e.g. `[store_nbr, family]`); the UI field is now a multi-column picker. RMSLE as a forecast metric and score. `examples/store_sales.yaml`.
- The UI page adds `?v=<last change>` to its scripts and styles, so browsers don't keep old copies after an update.

### Verified on real data
- Kaggle Store Sales from the UI with national holidays and oil prices joined in: 3,000,888 rows kept, 1,782 daily series, no warnings, RMSLE 0.410 (0.409 without joins), 11 minutes. The final test step took 2.7 minutes, down from 24 before the TimesFM 3 batch / history change.

### Changed
- `auto_ets` is raced only once with `ets` (the same model in AutoGluon 1.6), with a note in the results, and is removed from the UI list; old configs still work.
- TimesFM 3 predicts in batches of 32 instead of 4 (1.75x faster on CPU) and reads the last 1,024 steps instead of 2,048 (1.7x faster, same accuracy on Store Sales: RMSLE 0.401-0.403 for 512 / 1024 / 2048 days).
- Model files of an interrupted attempt are cleared before retraining; Hugging Face download notices and weight-loading bars are silenced.

### Docs
- `docs/PROJECT_MAP.md` rewritten against the code: separate PyCaret and forecast data flows, the file-based stage / adoption design, an "API at a glance" table, all current functions, tests, examples and contracts (forecast `checks.json` / `schema.json`, `data.joins`, `automl.db` job fields). REVIEW (A2 now partly done), docs index and assistant guide mention joins.
- Help: Store Sales step-by-step UI walkthrough (joins + forecasting Kaggle's test days), a results table of good and mistaken runs, "does joining always help?", UI notes for the join editor, a stronger warning about the frequency setting, two new problem rows. README: Store Sales results and the frequency check.

### Fixed
- A forecast with "How often" set finer than the dates (e.g. every hour for daily data) filled 96% of the steps with gaps, every model scored `nan`, and train crashed with `KeyError: 'id'`. Ingest now stops at once and names the right frequency; if no model can be scored, train explains why instead of crashing.
- Importing a YAML whose joins name file paths dropped the joins in the UI form.
- `on:` in YAML joins is read as the boolean `true` by YAML; it is now recognised as `on`.
- `columns: []` in a join brought every column instead of none.
- Forecasts stopped with "could not work out how often 'date' repeats" when a few dates were missing (e.g. shops closed on Christmas). The most common step between dates is now used, and the missing steps are filled.

## [0.5.0] - 2026-12-12

Time-series forecasting, and the remaining engineering items from the issue list: E-1, E-2, E-3, E-4, E-5, E-6, E-8, ML-11, UX-3. T-1 (replacing PyCaret) is deliberately not done; see ISSUES.

### Added
- **Forecasting** (`base.task: forecast`, `forecast:` section, `src/forecasting.py`). 30 models race on backtests inside the training part; the last `horizon` steps of every series are the exam:
  - statistics: seasonal naive, ETS / AutoETS, CES, Theta / dynamic Theta, ARIMA, NPTS;
  - intermittent demand: Croston, ADIDA, IMAPA;
  - LightGBM: recursive, direct, per step;
  - neural networks trained on your data: DeepAR, TFT, PatchTST, TiDE, DLinear, feed-forward, WaveNet;
  - zero-shot foundation models: Chronos-Bolt tiny/small/base and Chronos-2 (Amazon), Toto 2 (Datadog), and TimesFM 3 (Google, `google/timesfm-3.0-pytorch`) as a custom AutoGluon model (`src/forecast_models.py`).

  Further details:
  - covariates known in advance, duplicate aggregation, frequency detection and gap filling;
  - MAE / RMSE / MAPE / MASE / coverage of the 80% range, compared with "repeat the last season";
  - forecast chart, and future forecasts via `predict.py`;
  - the UI gets a Forecast problem type and settings section, and a zip download of the forecaster.
- Optional extras: `timeseries` (AutoGluon 1.6, TimesFM 3, PyTorch), `shap` (0.44), `tracking` (mlflow-skinny). Only base change when locking: `python-dateutil` 4.0.0 → 2.9.0.post0.
- **Jobs survive restarts and several workers** (E-1), via `app/jobstore.py`:
  - SQLite job state (WAL) and an atomic claim;
  - a global `AUTOML_MAX_JOBS` limit, with a heartbeat every 5 s;
  - jobs of dead workers resume from the first unfinished stage (orphan stage processes are stopped), and fail after 3 tries;
  - old `job.json` files are imported.
- **Reproducibility** (E-2): `reports/manifest.json` for every run (data / settings / code SHA-256, library versions), `POST /api/jobs/{id}/reproduce` + ⟲ Reproduce button with a match report, optional MLflow logging (`AUTOML_MLFLOW_URI`).
- **Models in use** (E-4), via `app/serving.py`:
  - registry with versions and roll-back, plus the stable `POST /api/models/{name}/predict-rows`;
  - prediction log with `prediction_id`, `feedback` and `monitor` (daily volume / confidence / drift, real-life scores vs the exam, warnings);
  - a "Models in use" page and a ⭐ Put in use button.
- **Separate model server** (E-8): `uvicorn app.model_server:app --workers N`, same storage, tokens and prediction log; per-model locks instead of one global lock.
- **Users and roles** (E-6): `scripts/users.py` and `storage/users.json` (SHA-256 token hashes), roles admin / editor / viewer, private datasets and runs per editor, ownership checked in the middleware, `GET /api/me`, user shown in the top bar, `Secure` cookie over HTTPS.
- **Exact SHAP** for tree models (ML-11): `explain_method` auto / shap / swap (`predict.py --explain-method`, API field); falls back to column swap with a note.
- **Guided mode** (UX-3): 4-step new-run page (default), "All options" switch remembered in the browser.
- **Slow-model warning before training** (E-3) in the side panel.
- Tests:
  - forecasting: config + end-to-end with TimesFM 3, a covariate and future rows;
  - job store: claim limit, dead-worker requeue, real resume;
  - users / roles, registry rules, and promote → predict on both servers → feedback → monitor;
  - reproduce + MLflow, SHAP vs swap;
  - two Playwright browser tests (`-m ui`).

### Changed
- **The UI is split** into `app/static/js/{core,form,side,job,compare,registry,main}.js` (plain scripts, still no build; E-5). `app.js` is gone.
- `dvc.yaml`: the train stage outputs the whole `models/` folder (model.pkl or forecaster/); ingest outputs `reports/manifest.json`; `forecast` params added to all stages.
- Runs record `owner`, `stages_done`, `attempts`, `reproduces`. Deleting a run that is in use is refused.
- `AUTOML_API_TOKEN` still works (as an admin). `GET /api/health` `auth_required` also reflects user accounts.

### Fixed
- UI crash after upload caused by per-task preset values (found by the browser test).
- PyCaret's `logs.log` no longer appears in the repo root.

### Upgrade notes
- Run `uv sync` (base), plus `--extra timeseries` for forecasting, `--extra shap`, `--extra tracking` as needed, and `uv run playwright install chromium` for the UI tests.
- Existing runs are imported into `storage/automl.db` automatically on first use.
- With a users file present, everyone needs a token; runs and datasets created before have no owner and stay visible to all editors.

## [0.4.0] - 2026-12-11

ML-1, ML-3, ML-5, UX-1 and UX-2 from the issue list.

### Added
- **Why this prediction** (ML-3): top 3 reasons per row, e.g. `tenure = 2 (+31 pts)`. `predict.py --explain [N]`, `POST /predict?explain=true`, `predict-rows` with `"explain": true` (also structured `reasons`), and a checkbox in the UI. Each column is swapped for values from typical training rows (`models/background.csv`, new train output) and the change in the prediction is measured (`src/explain.py`). Works for every model, no new dependency (chosen over SHAP). About 0.1 s for 200 Titanic rows.
- **Fairness report** (ML-5): `data.sensitive_columns`. Test scores per group (selection rate, real rate, recall, precision; MAE for regression; numbers in 4 bands), with warnings for the four-fifths rule, a 10-point recall gap or a 1.5x error gap. Only groups with 50+ test rows (and 20+ real cases for recall) are compared. Works for columns in `drop_columns`. New file `data/processed/test_groups.csv`; `summary.json` → `fairness`; results page card.
- **Exam lock** (ML-1): `"lock_test": true` in `POST /api/train` (checkbox in the UI) hides the test scores, ranges, examples and fairness until `POST /api/jobs/{id}/unlock-test`. Results return `cv_score`, `test_locked` and `exam_views`; a reminder appears when more than 3 runs on the same file show their exam score.
- **"What matters most?"** (UX-1): one plain question in step 1 sets `compare.sort_metric` and `threshold.metric` together (`options.GOALS`: two-answer, multi-answer and number goals).
- **Data report** (UX-2): `checks.data_quality` (duplicates, constant and mostly empty columns, extreme values, near-identical column pairs, target balance, long-tailed targets) in `GET /api/datasets/{id}/checks` → `quality`, shown with a bar chart of the answers after picking the target.
- Tests: 10 fast unit tests (data report, fairness, reasons), 2 API tests (exam lock + CV ranking, data report), 1 end-to-end test (fairness + reasons), 1 config test.

### Changed
- **Runs are ranked by CV (training) score**: the runs sidebar shows `CV <metric>` instead of the test F1/MAE, and the compare page sorts runs best CV first, marks the best, and shows 🔒 for hidden exam scores.
- The data check now runs when a target is picked even with `leakage_check: off` (for the data report); the leak warning stays hidden then.

### Upgrade notes
- Models trained before 0.4.0 have no `models/background.csv`: explaining them gives a clear error asking to retrain. Everything else works.

## [0.3.0] - 2026-12-11

Seven items from the issue list: ML-2, ML-4, ML-6, ML-7, ML-8, E-7 and part of E-3.

### Added
- **Drift warnings at predict time** (ML-6). `models/schema.json` now records each column's normal values (range and percentiles for numbers, the list of values for text with ≤ 50 values, empty share). New data is compared to them: out-of-range numbers, never-seen categories, much emptier columns and a shifted typical value give a plain-English note. Predictions still run. Shown by `predict.py`, the CSV predict endpoint (`notes`), `predict-rows` and the UI. The test set gets the same check (`summary.json` → `test_drift`).
- **Tune the top N models** (ML-2): `tune.top_n` (default 1). The best model *after* tuning wins; the results page shows before/after for each.
- **Tuning time limit** (E-3): `tune.time_limit` in minutes; tries are cut to fit, estimated from each model's comparison time.
- **Quick look on a sample** (E-3): `data.sample_rows`. Keeps class balance, whole groups and time order.
- **Slow-model warning** (E-3): KNN, RBF-SVM, Gaussian Process, MLP and `fix_imbalance` above 50,000 training rows (`summary.json` → `warnings`, shown on the results page).
- **Free-text columns** (ML-4): detected automatically; `data.free_text: drop` (default) / `use` (TF-IDF word counts) / `keep`.
- **Model download as .zip** (E-7): `GET /api/jobs/{id}/bundle` with `model.pkl`, `schema.json`, `params.yaml` and a README with code that applies the cut-off. The UI's main download button now gives the zip.
- `checks.py`: `sample_rows`, `find_free_text`, `drift_report`, `threshold_gain_share`; `best_threshold` returns `good_range`.
- Tests: 11 fast unit tests, a bundle API test, 2 end-to-end tests (top-N tuning with time limit; free text drop/use + drift on predict); the group-split test now also draws a chart.

### Changed
- **The yes/no cut-off is more careful** (ML-7). It stays at 50% when 50% is among the near-best cut-offs, or when the gain beats 50% in fewer than 90% of 200 resamples of the training rows. `summary.json` → `threshold` gains `good_range` and `gain_share`; the results page shows both. Titanic now keeps 50% (F1 0.742 vs 0.745 before); on a Titanic time split F1 went from 0.74 to 0.77 and on a group split from 0.68 to 0.71. Telco (0.33) and credit card (0.11) are unchanged.
- **Group split: PyCaret's chart hold-out is picked by group** (ML-8), passed as `setup(test_data=...)`.
- Tuning keeps the original model by comparing with the leaderboard's CV score itself. The "after tuning" score in the results is now the score of the model that was kept.
- `predict.py` prints the cut-off as a plain line instead of a `note:` (notes are now warnings).
- Free text is dropped by default. Runs with a sentence column now train without it (noted in the results).

### Fixed
- `uv run pytest` failed for the API tests (`No module named 'app'`); the pytest config now sets `pythonpath`.

### Benchmarks (unchanged settings)
| Dataset | AUC | F1 | Cut-off |
|---|---|---|---|
| Titanic | 0.825 | 0.742 | 0.50 (kept: gain not reliable) |
| Telco | 0.839 | 0.612 | 0.33 |
| Credit card | 0.956 | 0.775 | 0.11 |
| Credit card, `sample_rows: 30000` | 0.906 | 0.588 | (11 s; only 10 fraud rows in the test set) |

### Upgrade notes
- Models trained before 0.3.0 have schemas without training stats: they predict as before, without drift notes.
- If a column of sentences mattered to you, set `data.free_text: use` (word counts) or `keep` (old behaviour).

## [0.2.0] - 2026-12-11

Fixes from the project review: all five 🔴 "fix first" items, plus several 🟠 ones.

### Added
- **Group and time split** (`data.split: random | group | time`, `data.group_column`, `data.time_column`). Group split keeps every group entirely in train or test; time split trains on the oldest rows and tests on the newest. PyCaret's CV folds follow the same rule (`groupkfold` / `timeseries`). The split column is not used as a model input.
- **Leakage check** (`data.leakage_check: warn | drop | off`, `data.leakage_threshold: 0.98`). Every column is scored on its own, out-of-fold, on training rows only. Results are in `data/processed/checks.json` and `summary.json`, and in the UI before training (`GET /api/datasets/{id}/checks`) and on the results page.
- **Yes/no cut-off optimization** (`threshold:` section). It is chosen from out-of-fold predictions on the training rows, never the test set, and used by evaluate, predict and the API. The results page compares it with the 50% cut-off.
- **Column check before predicting**: `models/schema.json` stores the training columns and types. Missing columns or text in number columns stop with a clear error; extra columns are ignored; order doesn't matter. Used by `predict.py`, the CSV predict endpoint and `predict-rows`.
- **95% confidence ranges** (bootstrap) for every test score, shown under each score card and on the compare page.
- **Compare runs** page (`#/compare`) and `GET /api/compare?ids=…`: scores with ranges, cut-off, leak flags, and every setting that differs.
- **Real-time prediction** `POST /api/jobs/{id}/predict-rows` (JSON rows in, predictions out, model cached in memory).
- `GET /api/jobs/{id}/schema`.
- **Optional access token** `AUTOML_API_TOKEN` (header `X-API-Key` or cookie `automl_token`). The UI asks once. Adds `POST /api/auth`.
- **Upload size limit** `AUTOML_MAX_UPLOAD_MB` (default 200). Uploads are streamed to disk instead of read into memory, and a failed upload leaves no folder behind.
- **Storage cleanup**: `scripts/cleanup_storage.py --days N [--dry-run]`, `AUTOML_KEEP_DAYS` at startup, `POST /api/storage/cleanup` (dry run by default). Never touches running jobs or datasets still in use.
- **Automated tests** (`tests/`, pytest): 28 fast unit/API tests, 4 end-to-end training runs, 3 Kaggle score floors (`AUTOML_BENCH_DIR=… pytest -m bench`).
- `src/checks.py` (split, leakage, cut-off, schema, bootstrap; no PyCaret import) and `src/storage_cleanup.py`.
- Dev dependency group: `pytest`, `httpx`.
- `docs/` folder: review, issues, features, project map, changelog, archive, assistant guide.

### Changed
- **Target guess** uses column names (churn, label, price, survived…) before falling back to the last non-ID column (`suggested_target` in the upload response).
- **CORS is closed by default.** Set `AUTOML_CORS_ORIGINS` to allow other sites.
- `GET /api/health` no longer shows the server's storage path; it now reports `auth_required` and `max_upload_mb`.
- `predict.py` output keeps all your input columns (including ones the model ignores) next to the predictions, and exits with code 2 on column errors.
- `dvc.yaml`: `models/schema.json` is a train output; `threshold` and `data.split/group_column/time_column` are train params; `src/checks.py` is a dependency.
- UI form: new "How to pick the exam rows", "Check for answer-revealing columns" and "Yes / no cut-off" options; "Charts" is now section 8.

### Fixed
- Group split crashed when the group column had empty values mixed with numbers (found by the new tests).

### Benchmarks (quick settings, no tuning)
| Dataset | AUC | F1 | Cut-off |
|---|---|---|---|
| Titanic (lr, rf) | 0.83 | 0.74 | 0.33 |
| Telco (lr, rf) | 0.84 | 0.61 | 0.33 |
| Credit card (lr) | 0.96 | 0.78 (precision 83%, recall 73%) | 0.11 |

### Upgrade notes
- Models trained before 0.2.0 have no `models/schema.json`. They still predict (with a note), without the column check, at 50%.
- If you call the API from another website, set `AUTOML_CORS_ORIGINS`.
- Run `uv sync` to install the test tools.

## [0.1.0] - 2026-12-08

First working version.
- Config-driven PyCaret + DVC pipeline: ingest → train → evaluate, `params.yaml` validation, 9 example configs, sample-data generator.
- FastAPI server + plain-JS UI: upload, form generated from `options.py`, presets, background jobs with live progress and leaderboard, plain-language results, charts, model download, CSV prediction.
- Per-model fixed settings (`compare.model_params`) kept out of tuning.
- Workarounds for 4 PyCaret bugs and fixes for 3 bugs of our own.
