# Contributing to Candor

Thanks for helping! Candor is a small project, so every bug report, doc fix and pull request matters.
New here? Look at the **good first issues** in [docs/ROADMAP.md](docs/ROADMAP.md).

By taking part you agree to the [Code of Conduct](CODE_OF_CONDUCT.md). Found a security problem? Don't open an
issue: see [SECURITY.md](SECURITY.md).

## Set up (5 minutes)

On a Mac, first run `brew install libomp` once (LightGBM needs it). On a minimal Linux: `sudo apt install libgomp1`.

```bash
git clone https://github.com/sahilsnghai/candor-ml.git && cd candor-ml
uv sync                                    # Python 3.11 + the pinned PyCaret stack + test tools
uv run playwright install chromium         # once, for the browser tests
uv run pytest -m "not slow"                # fast tests, about 15 seconds
uv run python -m app.serve                 # the UI at http://127.0.0.1:8000
```

Optional extras: `uv sync --extra timeseries --extra shap --extra tracking --inexact`.

## Before you open a pull request

```bash
uv run ruff check .                        # style and mistakes
uv run pytest -m "not slow"                # after every change
uv run pytest                              # everything, incl. real training and the browser (about 6 minutes)
for f in app/static/js/*.js; do node --check $f; done
```

- One change per pull request, with a test that **fails before** your change and passes after it.
- Never make an existing test weaker. If a test has to change, say why in the pull request.
- Add a line to [docs/CHANGELOG.md](docs/CHANGELOG.md) under "Unreleased".
- Commit messages: `fix: …`, `feat: …`, `docs: …`, `test: …`, `ci: …`, `chore: …`.

## Rules that keep Candor honest

1. **Never use the test rows to choose anything**: not the model, the cut-off, the columns, or fill values.
   Choices come from cross-validation on the training rows; `src/evaluate.py` only reports.
   `tests/test_test_rows.py` checks this end to end.
2. **The CLI and the API run the same scripts** in `src/`. Don't add training logic that only the API has.
   `tests/test_parity.py` checks they give identical results.
3. **Don't upgrade** PyCaret, scikit-learn, numpy, pandas or Python. They are pinned because newer versions
   break PyCaret 3.3.
4. Anything computed from the test rows must stay hidden while the exam is locked: summary keys go into
   `EXAM_KEYS` (`src/evaluate.py`) and `TEST_ONLY_SUMMARY_KEYS` (`app/main.py`), printed text goes through
   `utils.exam_print`, charts go to `reports/exam_plots/`. `tests/test_exam_lock.py` checks every route.
5. `src/checks.py` and `src/explain.py` must not import PyCaret; `src/forecasting.py` imports AutoGluon only
   inside functions (it's optional).
6. For two-class problems the positive class is the **alphabetically last** label everywhere.

## Where things are

| Folder / file | What it does |
|---|---|
| `src/ingest.py`, `src/train.py`, `src/evaluate.py` | the three pipeline stages (top-to-bottom scripts, numbered sections) |
| `src/checks.py` | data checks: split, leaks, dates, joins, drift, confidence ranges (no PyCaret) |
| `src/forecasting.py` | forecasts (AutoGluon); the stages hand over to it |
| `src/settings.py` | runtime settings from `configuration.json` |
| `app/main.py` | the API; `app/static/` the plain-JS UI (no build step) |
| `app/options.py` | every UI option and its help text (the form is generated from it) |
| `params.yaml` | ML settings and their defaults (the one source of defaults) |
| `tests/` | `-m slow` trains real models; `-m bench` checks Kaggle score floors |

## Adding a setting

1. A default with a comment in `params.yaml`.
2. A check with a plain-English message in `utils.config_errors`.
3. Use it in the stage script and add it to that stage's `params:` in `dvc.yaml`.
4. A field with help text in `app/options.py`.
5. Document it in [docs/REFERENCE.md](docs/REFERENCE.md), add a test and a CHANGELOG line.

## Style

- Python: short functions, comments that say **why**, f-strings, no heavy type abstractions.
- Messages people read (errors, help, warnings) are **plain English for non-experts**: what happened, why it
  matters, what to do.
- JavaScript: plain ES2020, no framework. Insert every user or data value into HTML with `esc()`. The JS files
  share one global scope, so never reuse a top-level name from another file.
- Errors in `src/predict.py` go to stderr as `ERROR: <message>` with exit code 2.

## License

By contributing you agree that your work is licensed under the [Apache License 2.0](LICENSE), like the rest of
Candor.
