# Guide for AI assistants (and new contributors)

Read this before changing code. Map of the code: [PROJECT_MAP.md](PROJECT_MAP.md). Open problems: [ISSUES.md](ISSUES.md).

## What this is
A config-driven AutoML pipeline for **one clean table** (other files can be joined in by key: `data.joins`): PyCaret does classification/regression, AutoGluon (optional extra) does time-series forecasting incl. Chronos, Toto and TimesFM 3, DVC handles reproducibility, and a FastAPI + plain-JS UI is built for **non-technical users**. Everything runs locally. Strengths to protect: plain-language explanations, reproducible runs, data never leaves the machine.

## Commands
```bash
uv sync                                    # install (Python 3.11, pinned PyCaret stack + pytest)
uv sync --extra timeseries --extra shap --extra tracking --inexact   # optional: forecasting, SHAP, MLflow
uv run playwright install chromium         # once, for the browser tests (-m ui)
uv run pytest -m "not slow"                # ~1 s, run after every change
uv run pytest                              # + end-to-end training, forecasting, serving, UI (~3 min), before finishing
AUTOML_BENCH_DIR=<dir> uv run pytest -m bench   # Kaggle score floors, if the CSVs are available
uv run python -m app.serve                 # UI at http://127.0.0.1:8000, API docs at /docs (settings: configuration.json)
dvc repro                                  # CLI pipeline with params.yaml
for f in app/static/js/*.js; do node --check $f; done   # syntax per file (no build step)
grep -ho "^const [A-Za-z_]*\|^let [A-Za-z_]*\|^function [A-Za-z_]*\|^async function [A-Za-z_]*" app/static/js/*.js | awk '{print $NF}' | sort | uniq -d   # must print nothing
uv run python -m app.serve --model-server --workers 4   # prediction-only server for models in use (port 8001)
python scripts/users.py add NAME --role editor                 # accounts (admin | editor | viewer)
```

## Rules

**Never break these:**
1. **Don't upgrade** PyCaret, scikit-learn, numpy, pandas or Python; they are pinned because newer versions break PyCaret 3.3.
2. **Never use the test set to choose anything** (model, cut-off, features). Choices come from cross-validation on training rows. `evaluate.py` only reports.
3. **Keep the PyCaret workarounds** listed in [ARCHIVE.md](ARCHIVE.md) (P-1…P-4).
4. Positive class for two-class problems = **alphabetically last label** everywhere (matches PyCaret's encoding).
5. CLI and API must run **the same scripts** in `src/`. Don't add API-only training logic.
6. `src/checks.py` and `src/explain.py` must not import PyCaret; `src/forecasting.py` imports AutoGluon only inside functions (it's optional).
7. Forecasts use the same three stage scripts (they hand over to `forecasting.py` at the top). Don't add a separate forecast pipeline.
8. New `/api/jobs/<id>` or `/api/datasets/<id>` routes are permission-checked by the middleware automatically; other new write routes need a decision for viewers (`VIEWER_POST_OK`) and admins (`ADMIN_ONLY`).

**When adding a parameter:**
1. Default + comment in `params.yaml`
2. Validation in `utils.config_errors` (plain-English message)
3. Use it in the stage script; add it to that stage's `params:` in `dvc.yaml`
4. A field with help text in `app/options.py` (the UI form is generated from it). If it's a new section, add the section name to `buildParams()` in `app/static/js/form.js` and to `build_params()` in `main.py`
5. Document it in `README.md` section 6, add a test, and add a line to `docs/CHANGELOG.md`

**When adding an output file:** add it to `outs` in `dvc.yaml` and to [PROJECT_MAP.md](PROJECT_MAP.md) → Contracts.

## Style
- Python: short functions, comments that explain **why**, f-strings, no type-heavy abstractions. Stage scripts are top-to-bottom scripts with numbered sections. Keep it that way.
- User-facing text (errors, UI help, warnings) is **plain English for non-experts**: say what happened, why it matters, and what to do. No jargon without an explanation.
- JS: plain ES2020, no framework, no build. Template strings + `esc()` for **every** user/data value inserted into HTML.
- The JS files are classic scripts sharing ONE global scope: never declare a top-level name that another file already has (run the duplicate check above), and guard `$("#x")` bindings that only exist in some views / guided steps.
- Errors in `predict.py` go to stderr as `ERROR: <message>` with exit code 2. The API strips the prefix.

## Gotchas
- `utils.ROOT` comes from `PIPELINE_RUN_DIR` (API runs) or the repo (CLI). Always build paths from `ROOT`, never from the current working directory.
- Stage scripts talk to the API only through `@@PROGRESS <pct> <msg>` lines and the files in `reports/`.
- `preprocess:` keys go straight to PyCaret `setup()`. `train.py` removes keys that conflict with the split settings, and classification-only/regression-only keys.
- PyCaret's own internal hold-out (30% of train) is only used for charts. With `split: group`, `train.py` picks it by group and passes it as `setup(test_data=...)` (`fold_groups` stays indexed like the full train).
- `models/schema.json` features carry training stats (min/max/p01/p99/median, category list). Older schemas don't: `drift_report` must keep skipping columns without stats.
- Anything computed on the **test** rows: summary keys go into `EXAM_KEYS` in `evaluate.py` (written as `summary.exam_keys`) and `TEST_ONLY_SUMMARY_KEYS` in `app/main.py`; printed text goes through `utils.exam_print` (never `print`: the run log is readable while locked); charts go to `reports/exam_plots/`. `tests/test_exam_lock.py` sweeps every route.
- `ingest.py` keeps `sensitive_columns` aside before `drop_columns`, so fairness works for columns that aren't model inputs. `test_groups.csv` must stay in the same row order as `test.csv`.
- `train.py` tunes with `choose_better=False` and compares against the leaderboard score itself (PyCaret's own choose_better re-fits the original and shows the tuned scores).
- `app/` code is loaded once when the server starts (no `--reload` by default): tell users to restart after app changes. Restarting during a run is safe (the running stage is adopted, see below). `src/` stage scripts run fresh per job and need no restart.
- Runtime settings come from `src/settings.py` (`configuration.json`, then `AUTOML_*` env vars); never read `os.environ` for a setting directly. `app/main.py` loads them at import. Tests reload the module (see `tests/test_api.py::make_client`).
- Job state lives in `storage/automl.db` (`app/jobstore.py`); `job.json` is only a mirror. Update jobs through `jobs.update`, never by writing `job.json`.
- PyCaret writes `logs.log` into the current folder when imported in-process: keep `PYCARET_CUSTOM_LOGGING_PATH` set (server: storage/, tests: /dev/null).
- Stage processes are NOT piped to the server: they append to `log.txt` and write `.exit_<stage>`; `JobManager._watch` tails the file. Keep it that way, or server restarts / `--reload` kill running trainings again.
- `data.joins` paths are resolved to absolute paths in `models/schema.json`; `utils.predict_frame` re-joins new rows (unless they already have the columns). In joins, `columns: []` means none and a missing `columns` means all.
- YAML reads an unquoted `on:` as `True`: always go through `checks.normalize_joins` before reading `j["on"]`.
- Presets hold per-task dicts (`{"forecast": [...]}`); a value for another task must be skipped, not copied.
- Changing a default in `params.yaml` changes what UI users get too (the UI merges defaults when `merge_defaults` is true).

## Docs to keep current
`README.md` (users), `docs/HELP.md` (beginners; also the UI's Help page: keep its YAML examples valid), `docs/CHANGELOG.md` (every change), `docs/ISSUES.md` (move fixed items to `docs/ARCHIVE.md`), `docs/FEATURE.md`, `docs/PROJECT_MAP.md` (when files or contracts change).
