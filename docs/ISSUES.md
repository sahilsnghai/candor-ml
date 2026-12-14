# Known issues and open work

Open items, most important first. Each one says what can go wrong, so you can judge the risk. Fixed items move to [ARCHIVE.md](ARCHIVE.md). Origin: the [project review](REVIEW.md).

Severity: 🔴 can give wrong results · 🟠 limits real use · 🟡 nice to have

---

## ML: can affect results

### ML-11 🟡 Per-row reasons are an approximation
`src/explain.py` swaps one column at a time for typical training values. Effects that only appear when two columns change together are split between them or missed, and strongly related columns can share or swap credit. Good enough to answer "why" for a person; not an audit tool.
- **Idea:** offer exact SHAP for tree models as an optional extra (`shap~=0.44`, the version PyCaret 3.3 expects).

### ML-12 🟡 Fairness report limits
Only reports per group on the test set (one column at a time, no combinations like "older women"); small test sets give few groups with enough rows. It describes gaps, it doesn't fix them (no re-weighting or per-group cut-offs).

### ML-13 🟡 Exam lock is per run, not enforced
`lock_test` is opt-in, and the CLI (`dvc metrics show`) always shows the test score. `exam_views` counts runs on the same uploaded file, not the same test rows (different `test_size`/`split` give different exam rows).

### ML-10 🟡 Drift check limits
The predict-time drift check (0.3.0) looks at one column at a time (range, unseen categories, empty share, median). It misses changes in how columns relate to each other and slow shifts inside the training range, and it can't tell whether a change matters to the model.

### ML-9 🟡 Leakage check limits
It scores one column at a time, so it misses leaks spread across two columns (e.g. `total - paid`), and leaks below the cut-off (default 0.98). Honest strong columns can reach ~0.95 (credit-card V14), so lowering the cut-off will cause false alarms.

---

## Engineering

### E-9 🟡 Job store is one SQLite file on one disk
Several workers / servers can share it only if they share the disk (`storage/`). Not a multi-machine cluster: for that, move job state to Postgres and runs to shared storage. A stage that is still running when the server restarts is adopted and continues; only when the stage process itself dies (machine reboot, kill) is the stage restarted from its beginning (no checkpoints inside a stage). Adoption needs the new server on the same machine.

### E-10 🟡 Accounts are basic
Users file + per-user tokens + 3 roles. No single sign-on, no password reset (an admin issues a new token), no teams or sharing of a single run with one other editor (viewers see everything; editors only their own). Tokens travel in a header or cookie: use HTTPS.

### E-11 🟡 Monitoring needs outcomes sent back
Live quality is only known for predictions whose real outcome comes back via `/feedback`. Predictions made through a run's own `/predict` or `/predict-rows` (not a model in use) are not logged. There are no alerts (e-mail / Slack): warnings show on the page and in `/monitor`.

### E-3 🟡 Slow on big data (mostly fixed)
- **Done:** quick look (`data.sample_rows`), `tune.time_limit`, warnings for slow models in the log, results and (0.5.0) in the form before starting.
- **Still open:** `compare.budget_time` is checked between models, so one slow model can still run long. The cut-off search re-trains the final model K more times (capped by `threshold.max_rows`).

### E-12 🟡 Browser tests cover the main path only
`tests/test_ui.py` drives a guided run, the forecast form, the join editor, the models-in-use page and the Help page in headless Chromium. Not covered: compare page interactions, prediction upload in the UI, the per-model settings editor, mobile layout. The JS files share one global scope: two files declaring the same top-level name break the page (see CLAUDE.md).

---

## Forecasting

### FC-1 🟡 Forecasting limits
- Covariates must be numbers known in advance; categorical covariates and "past-only" covariates (known only historically) are not passed yet (TimesFM 3 and Chronos-2 support both).
- One horizon per model; no hierarchy (shop totals vs product level) or reconciliation.
- Neural models trained on your data (DeepAR, TFT, PatchTST, WaveNet) are slow on CPU; foundation models download 30 MB-1.3 GB once.
- Joins (`data.joins`) add columns but there are no **static** series features yet: store details like city or type are added as columns, which forecasts can only use if they are numbers (as covariates).
- The UI join editor has no "columns to bring" choice (YAML `columns:` only): every column of the other file is joined, and its text columns also appear in the "known in advance" picker, where they fail with an error if ticked.
- A file uploaded only to be joined is also offered as a main table in "or use an uploaded file".
- Joined columns are not checked for "known in advance": oil prices or transactions joined as covariates silently use future values in the exam. The docs warn; the tool doesn't.
- No fairness, drift or per-row reasons for forecasts; the exam is one window (the last `horizon` steps), so its score is noisy on few series.

---

## Technical risk

### T-1 🟠 Hard dependency on PyCaret 3.3
- Python ≤ 3.11 only; scikit-learn 1.4.2, numpy 1.26.4 and pandas 2.1.4 are pinned because newer versions break PyCaret.
- Four PyCaret bugs needed workarounds (see [ARCHIVE.md](ARCHIVE.md)); more will come.
- **0.5.0:** forecasting already runs on AutoGluon (no PyCaret), and the optional extras install next to the pins.
- **Long-term option:** move classification/regression to AutoGluon-Tabular or an own scikit-learn + Optuna pipeline. Not done: it replaces the engine under every feature built so far (P-1…P-4 workarounds, cut-off, tuning control, explanations). The tests (Kaggle score floors, UI test) are the safety net for that switch.

---

## Scope and strategy

### S-1 Positioning
"Data in, best model out" already exists (PyCaret, AutoGluon, H2O, FLAML, Vertex/SageMaker/Azure AutoML). What's distinctive here: plain-language explanations for non-technical users, reproducible runs, and fully local (data never leaves the machine; foundation models download their weights, they don't upload data). New work should strengthen those three.

### S-2 The hard part happens before the CSV
Defining the question (what counts as churn: 30 or 90 days?), joining tables, and building features are outside the pipeline. The project assumes one clean table with a target column.

### F-1 🟡 Data types not supported
Tabular classification, regression and time-series forecasting are supported. Not: images, clustering, anomaly detection, multiple tables. Free text only as word counts (`free_text: use`), no language models.
