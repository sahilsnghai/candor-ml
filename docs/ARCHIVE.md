# Archive

Resolved issues and past decisions, kept so nobody "fixes" a workaround back into a bug. Open items are in [ISSUES.md](ISSUES.md).

---

## PyCaret 3.3 bugs and their workarounds

Don't remove any of these without re-running `uv run pytest` and the benchmark tests.

| # | Bug | Symptom | Workaround | Where |
|---|---|---|---|---|
| P-1 | Wrong Recall/Precision/F1 with text labels (yes/no) | PyCaret averaged over **both** classes, so the leaderboard and `metrics.json` disagreed | Replace the three metrics with positive-class versions (`average="binary", pos_label=1` on the encoded label) right after `setup()` | `src/train.py` after setup |
| P-2 | `polynomial_features` + `feature_selection` crash | Exception inside setup/compare | Blocked in config validation with an explanation | `utils.config_errors` |
| P-3 | `polynomial_features` + `remove_outliers` crash | Exception in `finalize_model` | Blocked in config validation | `utils.config_errors` |
| P-4 | Yeo-Johnson fails on very large values | scipy `BracketError` in setup (e.g. costs in the 10,000s) | Catch it and switch that transform to `quantile`, with a note in the results | `src/train.py` setup loop (`FALLBACKS`) |

Also pinned on purpose: scikit-learn 1.4.2, numpy 1.26.4, pandas 2.1.4, Python 3.11 (newer versions break PyCaret 3.3).

## Our own bugs found by manual testing (v0.1.0)

| # | Bug | Fix |
|---|---|---|
| O-1 | Duplicate rows were checked **after** dropping ID/name columns, so different passengers with the same age/class/fare were deleted as "duplicates" | Duplicates are checked on the original rows, before `drop_columns` (`ingest.py` step 1) |
| O-2 | Results page said "each class" instead of the positive label for two-class runs | Use `summary.positive_label` from `evaluate.py` |
| O-3 | Results verdict line was wrong/misleading in some cases | Verdict rewritten, plus warnings for "accuracy ≈ always guessing the majority" and "most alarms are false" |

## Found by the new tests (v0.2.0)

| # | Bug | Fix |
|---|---|---|
| O-4 | Group split crashed (`'<' not supported between float and str`) when the group column had empty values | Group ids converted to text after filling empty ones (`checks.split_data`) |
| O-5 | Leakage check scored a perfect "0 for no, >0 for yes" column at only 0.98 (quantile bins mixed the zeros with small positives) | Number columns are also scored directly as a ranking (AUC of the raw value / R² of a straight line); the higher score counts |
| O-6 | Leakage check flagged an honest credit-card column (V12 ≈ 0.955) on some splits | Default cut-off raised 0.95 → 0.98; on big data, rows are sampled **per class** so a rare class keeps enough rows (scores became stable at ≈ 0.947) |

## Review items resolved in v0.2.0

From the [review](REVIEW.md). Details in [CHANGELOG.md](CHANGELOG.md).

| Review ref | Item | Resolution |
|---|---|---|
| B1 / E3 | Always random split | `data.split: group / time`, CV folds follow it |
| B2 / E2 | No leakage check | `data.leakage_check`, UI warning before training |
| B3 / E1 | Fixed 50% cut-off | `threshold:` optimized out-of-fold on training rows |
| B5 / E8 | No confidence range | Bootstrap 95% ranges |
| B7 / E4 | No column check at predict time | `models/schema.json` + `check_columns` |
| C / E5 | No automated tests | `tests/`, 35 tests incl. Kaggle score floors |
| C / E9 | No login, CORS `*`, no upload limit, no cleanup | `AUTOML_API_TOKEN`, `AUTOML_CORS_ORIGINS`, `AUTOML_MAX_UPLOAD_MB`, storage cleanup |
| C / E10 | No real-time predict | `POST /api/jobs/{id}/predict-rows` |
| D / E6 | No run comparison | Compare page + `/api/compare` |
| D | Target guessed from last column | Name-based guess |

## Issues resolved in v0.3.0

From [ISSUES.md](ISSUES.md). Details in [CHANGELOG.md](CHANGELOG.md).

| Ref | Item | Resolution |
|---|---|---|
| ML-2 | Only the winner was tuned | `tune.top_n` + `tune.time_limit`; the best model after tuning wins |
| ML-4 | Free text treated as categories | `data.free_text: drop / use / keep`, detected by `checks.find_free_text` |
| ML-6 | No drift check at predict time | Training stats in `schema.json`, `checks.drift_report`, notes in CLI/API/UI, `test_drift` |
| ML-7 | Cut-off on small data was noisy | Keep 50% when it is near-best (`good_range`) or the gain wins in < 90% of resamples (`gain_share`). Titanic time split: F1 0.74 → 0.77; Titanic group split: 0.68 → 0.71 |
| ML-8 | PyCaret's chart hold-out ignored the group split | Group-aware hold-out passed as `setup(test_data=...)`. Time split was already right (no shuffle = newest rows) |
| E-3 (part) | No quick-look mode, no tuning time limit, no slow-model warning | `data.sample_rows`, `tune.time_limit`, warning above 50,000 rows |
| E-7 | Downloaded `.pkl` didn't carry the cut-off | `GET /api/jobs/{id}/bundle` zip with schema, params and a README with working code |

## Found while fixing (v0.3.0)

| # | Bug | Fix |
|---|---|---|
| O-7 | `uv run pytest` (the documented command) failed for the API tests with `No module named 'app'`; it only worked as `python -m pytest` | `pythonpath = [".", "src"]` in the pytest config |
| O-8 | With `tune.choose_better`, the "after tuning" score in the results showed the tuned model's score even when the original was kept | Tuning compares with the leaderboard score itself and reports the kept model's score |

## Issues resolved in v0.4.0

| Ref | Item | Resolution |
|---|---|---|
| ML-1 | Test set "used up" by repeated runs | Runs ranked by CV score everywhere (sidebar, compare), opt-in exam lock (`lock_test`, `unlock-test`), `exam_views` reminder |
| ML-3 | No per-row explanation | Top 3 reasons per row (`src/explain.py`): `predict.py --explain`, `?explain=true`, `predict-rows` `explain` |
| ML-5 | No fairness check | `data.sensitive_columns` → per-group test scores and warnings (`checks.group_report`) |
| UX-1 | Metric choice was technical | "What matters most?" question sets `sort_metric` and `threshold.metric` together (`options.GOALS`) |
| UX-2 | Data report was partial | `checks.data_quality` in the `/checks` endpoint, shown after picking the target |

## Issues resolved in v0.5.0

| Ref | Item | Resolution |
|---|---|---|
| F-1 (part) | No time-series forecasting | `base.task: forecast` (`src/forecasting.py`): AutoGluon race of 30 models incl. Chronos-Bolt / Chronos-2 (Amazon), Toto 2 (Datadog), TimesFM 3 (Google, `src/forecast_models.py`), statistics, LightGBM, neural nets |
| E-1 | In-process job system | SQLite job store (`app/jobstore.py`): shared queue for several workers, heartbeat, resume from the unfinished stage |
| E-2 | UI runs not tracked | `reports/manifest.json` for every run, Reproduce (scores match exactly), optional MLflow (`AUTOML_MLFLOW_URI`) |
| E-3 (rest) | Slow-model warning only after training | Warning in the side panel before starting |
| E-4 | No registry / monitoring | Models in use (`app/serving.py`): names, versions, roll-back, prediction log, feedback, monitor + page |
| E-5 | One 1,148-line JS file, no UI tests | 7 plain-script files under `app/static/js/`, Playwright tests (`tests/test_ui.py`) |
| E-6 | One shared token | Users with per-user hashed tokens, roles admin / editor / viewer, private data per editor (`app/users.py`, `scripts/users.py`) |
| E-8 | One lock for all real-time predictions | Per-model locks; separate multi-worker model server (`app/model_server.py`) |
| ML-11 | Reasons only approximate | Optional exact SHAP for tree models (`--extra shap`, `explain_method`) |
| UX-3 | Too many options | Guided step-by-step mode (default) next to All options |

## Resolved after v0.5.0

| Item | Resolution |
|---|---|
| Join several files (asked for while testing Kaggle Store Sales) | `data.joins` |
| ETS and AutoETS raced twice (identical in AutoGluon 1.6) | Deduplicated |
| TimesFM 3 slow on thousands of series (batches of 4, 2,048 steps of history) | Batches of 32 and 1,024 steps: measured 1.75x and 1.7x faster, same accuracy |

## Found while fixing (v0.5.0)

| # | Bug | Fix |
|---|---|---|
| O-9 | The UI crashed after upload for classification: presets now hold forecast-only values, and copying an `undefined` value threw. Found by the new browser test | `applyPreset` skips values that don't apply to the current task |
| O-10 | After splitting `app.js`, a new top-level `STEPS` in `form.js` collided with `STEPS` in `job.js`; the whole of `job.js` failed to load. `node --check` checks one file and can't see it | Renamed; the browser test fails on any JS error; CLAUDE.md has a one-line duplicate check |
| O-11 | PyCaret wrote `logs.log` into the repo root whenever a model was loaded inside the server or tests | `PYCARET_CUSTOM_LOGGING_PATH` points into `storage/` (server) or `/dev/null` (tests) |
| O-12 | MLflow 3 refuses plain-folder stores (`file:./mlruns`) | Docs and tests use `sqlite:///mlflow.db` |
| O-13 | In guided mode the form code assumed the target dropdown was always on screen | Bindings check that the element exists |
| O-14 | Kaggle Store Sales stopped with "could not work out how often 'date' repeats": shops are closed on 25 December, so AutoGluon's exact check called the dates irregular | `forecasting.guess_freq`: the most common step between dates (daily here), missing days filled, with a note |
| O-20 | Store Sales with "How often" = every hour: 40,473 hourly steps per daily series (96% empty), all backtest scores `nan`, then `KeyError: 'id'` while building the leaderboard | Ingest refuses a frequency finer than the dates (`_step` vs `guess_freq`); train fails with a plain message when nothing could be scored |
| O-16 | The tool accepted `onpromotion` as a series column next to being a covariate: 6,457 fake series, 83% of rows silently averaged, 89% empty days, exams in 2014 (RMSLE 0.96, 2.4x worse than "repeat last week") | Validation refuses one column in two roles, pickers exclude each other, loud warnings for mass merging / empty steps / early-ending series |
| O-17 | `uvicorn --reload` restarted the server twice while files were edited and the 25-min race started over each time | Stages write to a file and are adopted by the next server (no restart of the stage); covered by a kill-the-server test |
| O-18 | YAML reads `on:` as the boolean `true`, so `on: [date]` failed validation | `normalize_joins` maps it back |
| O-19 | `columns: []` in a join brought all columns (an empty list is "falsy") | Explicit `is not None` check |
| O-15 | After an update the UI still showed the old single-column series picker: the server had been started before the change (no `--reload`) | Documented (restart after updates); the page now versions its script URLs so browsers don't keep old copies |

## Design decisions

| Decision | Why |
|---|---|
| The API runs the **same scripts** as `dvc repro` in a per-run folder (`PIPELINE_RUN_DIR`) | One code path for CLI and UI; runs can't overwrite each other or the DVC workspace |
| The UI form is generated from `app/options.py` | Form and pipeline can't drift apart; every option has help text in one place |
| `src/checks.py` doesn't import PyCaret | Fast unit tests; the API can import it without loading PyCaret |
| Cut-off chosen on out-of-fold **training** predictions, never the test set | Picking it on test would make the reported test score optimistic |
| Only move the cut-off if it gains > 0.005 | Avoid changing behaviour for noise (still noisy on small data, see ISSUES ML-7) |
| Positive class = alphabetically last label | Matches PyCaret's label encoder, so `predict_proba[:, 1]` is always the positive class |
| Group/time column is used for splitting but not as a feature | An ID or a raw date as input lets the model memorise instead of generalise |
| Leakage check runs on training rows only (pipeline) | Keeps the test set untouched; the UI pre-check on the whole file is for early warning only |
| Token auth is optional and off by default | Local single-user use stays zero-config; shared use is one env var away |
| Cut-off reliability rules are constants (0.01 tolerance, 90% of 200 resamples), not parameters | 40+ options is already a lot (UX-3); these only make the cut-off more conservative |
| Drift **warns**, never blocks | A model may still be useful on shifted data; the person deciding needs the facts, not a refusal |
| Drift: with < 20 rows every unusual value is reported, otherwise only when ≥ 5% of rows | Single-row API calls need per-row feedback; big batches always have a few outliers |
| Free text defaults to `drop` | As categories it never helps and slows training; TF-IDF can create thousands of columns, so it is opt-in |
| Own per-row reasons instead of SHAP | No new pinned dependency; works for every model incl. blends/stacks; speaks in the original columns. Exact SHAP for trees stays an option (ISSUES ML-11) |
| Fairness: compare only groups with 50+ rows and 20+ real cases | On Titanic (179 test rows) 33-40-row age bands gave gap warnings that were noise |
| Fairness warnings include the real rates | A different selection rate can be justified by different real rates; the person needs both numbers to judge |
| Exam lock is opt-in | Non-technical users expect to see a score; the lock is for people trying many variants |
| "What matters most?" is a UI helper, not a param | It only sets two existing params, so YAML/CLI users and the API are unchanged |
| Forecasting on AutoGluon, as an optional extra | It already races statistics, LightGBM, neural nets and Chronos / Toto with backtests; PyTorch (~1 GB) stays out of the default install |
| TimesFM 3 as a custom AutoGluon model | It races, ensembles and saves like the others instead of being a separate code path |
| Forecast exam = last `horizon` steps of every series; the race uses backtests before that | Same rule as everywhere: choices never see the exam |
| SQLite job store, not Redis/Celery | No extra service to run; enough for one machine with several workers |
| Own run manifest + Reproduce, not `dvc exp` | The project folder isn't a git repo, and UI runs live in `storage/`; MLflow stays optional |
| Users file with hashed tokens, not a login system | Local-first, no database of passwords; one command to add or revoke |
| Ownership checked once in the middleware | Every `/api/jobs/<id>` and `/api/datasets/<id>` route is covered automatically, including new ones |
| JS split into plain scripts, not ES modules | No build and no import/export rewrite of 1,200 lines; the browser test guards the shared global scope |
| Guided mode is the default | First-time, non-technical users see 4 short steps; experts switch once (remembered) |
| Model zip instead of wrapping the cut-off inside the `.pkl` | The `.pkl` stays a plain PyCaret pipeline that `load_model` understands; no custom classes to unpickle |
