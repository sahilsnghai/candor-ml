# Roadmap

Where Candor is going, and good places to start helping. Each item links to the limit it removes in
[LIMITATIONS.md](LIMITATIONS.md). Want one? Open an issue saying you're on it, so nobody does it twice.

Candor's three promises decide what gets built: **honest results**, **plain English**, and **your data stays on
your computer**. Ideas that weaken one of them won't be merged, however useful.

## Good first issues

Small, well-defined, and each comes with a pointer to where to start. See [CONTRIBUTING.md](../CONTRIBUTING.md)
for set-up.

| # | Task | Where to start | Size |
|---|---|---|---|
| 1 | **Browser test for the compare page**: open two finished runs, compare them, check the table and the chart | `tests/test_ui.py`, `app/static/js/compare.js` | S |
| 2 | **Browser test for prediction upload in the UI**: upload a CSV on a finished run, check the table and the download link | `tests/test_ui.py`, `app/static/js/job.js` | S |
| 3 | **Don't offer join-only uploads as a main table**: a file uploaded only to be joined shows up in "or use an uploaded file" | `app/static/js/form.js` | S |
| 4 | **Hide text columns from the "known in advance" picker** (they fail with an error when ticked) | `app/static/js/form.js`, dataset profile in `app/main.py` | S |
| 5 | **"Columns to bring" picker in the join editor** (YAML has `columns:`, the UI joins everything) | `app/static/js/form.js`, `app/options.py` | M |
| 6 | **Show the Candor version** in the UI footer and in `/api/health` | `app/main.py`, `app/static/index.html` | S |
| 7 | **`scripts/doctor.py`**: check Python version, installed extras, downloaded models and settings, and say in plain English what to fix | `scripts/`, `src/settings.py`, `src/forecasting.py` (`hf_cached`) | S |
| 8 | **List downloaded forecasting models on the Help page** (name, size, license) using `forecasting.WEIGHTS` and `hf_cached` | `app/main.py`, `app/static/js/help.js` | S |
| 9 | **Pre-commit hook** running `ruff check` and the JS duplicate-name check from CONTRIBUTING | new `.pre-commit-config.yaml`, `CONTRIBUTING.md` | S |
| 10 | **Phone layout pass**: the form and results pages at 375 px wide, fix what overflows | `app/static/style.css` | S |
| 11 | **Leak check for pairs**: also score the difference and ratio of the top few number columns, so `total - paid` leaks get flagged | `src/checks.py` (`leakage_report`), with a test in `tests/test_checks_review.py` | M |
| 12 | **Warn before training when a column is a date stored as text** and the split isn't by time (a common leak) | `src/checks.py`, `app/main.py` dataset checks | M |

S = an evening, M = a weekend.

## Next

- **Text columns as forecast covariates** (store type, city), and past-only columns from the main table
  ([Forecasting](LIMITATIONS.md#forecasting)).
- **An Apache-2.0 TimesFM option** (TimesFM 2.5 weights) next to the non-commercial TimesFM 3.
- **Fairness for combinations of groups** ("older women") with a clear "too few rows" rule
  ([fairness](LIMITATIONS.md#the-fairness-report-only-describes-gaps)).
- **Alerts** (email or chat) when live quality drops, and logging for a run's own predictions
  ([monitoring](LIMITATIONS.md#monitoring-needs-real-outcomes-sent-back)).
- **Exact reasons by default** for tree models once SHAP is light enough to install with Candor.

## Later

- **A second engine for classification and regression** (AutoGluon-Tabular, or scikit-learn + Optuna) to get off
  the PyCaret 3.3 pin ([pinned](LIMITATIONS.md#pinned-to-pycaret-33)). The benchmark score floors and the
  CLI/API parity test are the safety net for that switch.
- **Shared job storage** (Postgres + shared files) for more than one machine
  ([one computer](LIMITATIONS.md#one-computer-one-database-file)).
- **Single sign-on** and sharing one run with one other person
  ([accounts](LIMITATIONS.md#accounts-are-basic)).
- **Forecast totals across levels** (shop vs product) that add up.

## Not planned

- Sending your data to a cloud service. Candor stays local.
- Images, audio and large language models: other tools do these better.
