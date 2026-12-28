# Candor reference

Every setting, the web UI and API, the command line, outputs and troubleshooting, in full detail.
New to machine learning? Start with the [beginner's guide](HELP.md). Quick start and overview: the
[README](../README.md). Known limits: [LIMITATIONS.md](LIMITATIONS.md).

## Table of contents

1. [What this project does](#1-what-this-project-does)
2. [How it works (the flow)](#2-how-it-works-the-flow)
3. [Folder structure](#3-folder-structure)
4. [Prerequisites](#4-prerequisites)
5. [Setup, step by step](#5-setup-step-by-step)
6. [All parameters explained](#6-all-parameters-explained)
   - [6.1 base](#61-base) · [6.2 data](#62-data) · [6.2b split + leakage](#62b-how-the-test-rows-are-picked-and-the-leakage-check) · [6.2c joins](#62c-joining-other-files-datajoins) · [6.3 preprocess](#63-preprocess) · [6.4 compare + metrics](#64-compare-and-metrics) · [6.5 model list](#65-model-list) · [6.5b model settings](#65b-comparemodel_params-optional-fixed-settings-per-model) · [6.6 tune](#66-tune) · [6.6b threshold](#66b-threshold-the-yesno-cut-off) · [6.7 ensemble](#67-ensemble) · [6.8 reports](#68-reports) · [6.9 forecast](#69-forecast-predict-the-next-values-over-time)
7. [Examples (9 ready configs)](#7-examples)
8. [Running experiments with DVC](#8-running-experiments-with-dvc)
9. [Using your own data](#9-using-your-own-data)
10. [Predicting on new data](#10-predicting-on-new-data)
11. [Understanding the outputs](#11-understanding-the-outputs)
12. [Troubleshooting](#12-troubleshooting)
13. [Cheat sheet: which option when?](#13-cheat-sheet-which-option-when)
14. [Web UI and REST API](#14-web-ui-and-rest-api)
   - [14.8 users and security](#148-server-settings-users-and-security) · [14.9 models in use](#149-models-in-use-and-monitoring) · [14.10 model server](#1410-separate-model-server-heavy-traffic) · [14.11 reproduce + MLflow](#1411-reproducing-a-run-and-mlflow)
15. [Tests](#15-tests)

**New to machine learning?** Start with the beginner's guide: [`docs/HELP.md`](HELP.md) (also in the UI under **Help**): simple words, every option and model, a tuning guide, 19 examples and 6 Kaggle datasets to practise with.

More docs: [known limits](LIMITATIONS.md), [roadmap](ROADMAP.md), [changelog](CHANGELOG.md), [contributing](../CONTRIBUTING.md)

---

## 1. What this project does

| You give | You get |
|---|---|
| A CSV file | Clean train/test split |
| The name of the column to predict | A preprocessing pipeline (missing values, encoding, scaling...) |
| A list of models to try | A leaderboard of all models (cross-validated) |
| Tuning / ensemble choices | The best model, tuned, saved as `models/model.pkl` |
| | Test scores in `reports/metrics.json` |
| | Plots in `reports/plots/` |
| | Full version history of data, params, model and scores (DVC + Git) |

It supports **classification** (predict a category: yes/no, fraud/not fraud, species) and **regression** (predict a number: price, salary, demand).

---

## 2. How it works (the flow)

```
            params.yaml  (your control panel)
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────────┐
│ STAGE 1: ingest   (src/ingest.py)                                   │
│   data/raw/xxx.csv                                                  │
│     → drop ID columns → drop empty-target rows → drop duplicates    │
│     → split 80/20 (stratified)                                      │
│     → data/processed/train.csv + test.csv                           │
└─────────────────────────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────────┐
│ STAGE 2: train    (src/train.py)    uses ONLY train.csv             │
│   1. setup()          build preprocessing pipeline from `preprocess`│
│   2. compare_models() train every model with K-fold cross-valid.    │
│                       → reports/model_comparison.csv (leaderboard)  │
│   3. tune_model()     search better hyperparameters for the winner  │
│   4. ensemble         (optional) blend / stack / bag / boost        │
│   5. finalize_model() retrain on 100% of train.csv                  │
│                       → models/model.pkl  (preprocessing + model)   │
│                       → reports/best_model.json, reports/plots/     │
└─────────────────────────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────────┐
│ STAGE 3: evaluate (src/evaluate.py)                                 │
│   model.pkl + test.csv (never seen before) → reports/metrics.json   │
└─────────────────────────────────────────────────────────────────────┘
```

**Why three stages?** DVC remembers what each stage used. If you change only `compare.models`, DVC skips `ingest` and starts from `train`. If you change only `data.test_size`, everything re-runs. You never think about it; `dvc repro` just does the minimum needed.

**Why is test data kept separate?** Cross-validation scores are used to *choose* the model, so they are slightly optimistic. The test set is a fair "final exam" the model has never seen during choosing or tuning.

**Who does what:**

| Tool | Job |
|---|---|
| **PyCaret** | Preprocessing, training ~15 models, cross-validation, tuning, ensembles, plots |
| **DVC** | Runs the stages in order, skips unchanged stages, versions data and models, tracks experiments |
| **Git** | Versions the code and `params.yaml` |

---

## 3. Folder structure

```
candor-ml/
├── params.yaml              ← THE file you edit
├── dvc.yaml                 ← pipeline definition (stages, inputs, outputs)
├── pyproject.toml           ← dependencies for uv (pins Python 3.10–3.11)
├── .python-version          ← tells uv to use Python 3.11
├── requirements.txt         ← same dependencies for plain pip
├── src/
│   ├── utils.py             ← loads + validates params.yaml, shared predict helper
│   ├── checks.py            ← split, leakage check, yes/no cut-off, column check, confidence ranges
│   ├── storage_cleanup.py   ← deletes old runs/datasets from storage/
│   ├── ingest.py            ← stage 1: clean + leakage check + split
│   ├── train.py             ← stage 2: preprocess + compare + tune + ensemble + save
│   ├── evaluate.py          ← stage 3: test-set scores
│   ├── predict.py           ← use the model on new data (not part of pipeline)
│   ├── explain.py           ← "why this prediction" (column swap, optional exact SHAP)
│   ├── forecasting.py       ← base.task: forecast (AutoGluon; called by the 3 stages)
│   └── forecast_models.py   ← Google TimesFM 3 as an AutoGluon model
├── app/                     ← web UI + REST API (section 14)
│   ├── main.py              ← FastAPI server: upload, train, jobs, results, predict, models in use
│   ├── jobstore.py          ← job state in SQLite: shared queue, resume after restarts
│   ├── users.py             ← accounts, roles, ownership
│   ├── serving.py           ← registry, prediction log, feedback, monitoring, model cache
│   ├── model_server.py      ← separate prediction-only server (section 14.10)
│   ├── options.py           ← every option + plain-English help (drives the UI form)
│   └── static/              ← the UI (index.html, js/*.js, style.css)
├── storage/                 ← created by the API: uploaded datasets + one folder per run
├── scripts/
│   ├── make_sample_data.py  ← creates 4 practice datasets
│   ├── cleanup_storage.py   ← remove old UI runs: --days 30 [--dry-run]
│   └── users.py             ← add / list / remove accounts
├── tests/                   ← pytest: fast unit tests, end-to-end runs, Kaggle score floors
├── docs/                    ← project map, issues, features, changelog, design review
├── examples/                ← 9 ready params files (copy one over params.yaml)
├── data/
│   ├── raw/                 ← your CSV files go here (tracked by DVC)
│   └── processed/           ← created by stage 1
├── models/
│   ├── model.pkl            ← created by stage 2 (forecasts: forecaster/)
│   ├── background.csv       ← typical training rows, for per-row reasons
│   └── schema.json          ← columns + types + yes/no cut-off (checked by predict.py)
└── reports/
    ├── model_comparison.csv ← leaderboard of all models
    ├── best_model.json      ← winning model name + its parameters
    ├── metrics.json         ← test-set scores
    ├── summary.json         ← winner, cleaning steps, score after each step, leakage check,
    │                          cut-off, 95% confidence ranges
    ├── test_predictions.csv ← actual vs predicted for test rows
    └── plots/               ← png charts
```

---

## 4. Prerequisites

| Need | Why | Check with |
|---|---|---|
| **Python 3.11** (or `uv`, which installs it for you) | PyCaret 3.x does **not** install on Python 3.12 or newer | `python --version` |
| **Git** | DVC needs a Git repo; versions your code | `git --version` |
| **Mac only: `libomp`** | LightGBM / XGBoost need OpenMP, which macOS doesn't include. Install once with [Homebrew](https://brew.sh): `brew install libomp` | `brew list libomp` |
| **Minimal Linux: `libgomp1`** | The same OpenMP library. Desktops usually have it; servers and slim containers may not: `sudo apt install libgomp1` (Debian/Ubuntu) | `ldconfig -p \| grep libgomp` |
| ~2 GB free disk | PyCaret pulls in many libraries | |
| A code editor (VS Code) | To edit `params.yaml` | |
| Basic idea of a CSV / pandas | To understand your data | |

If you have Python 3.12+, install 3.11 from python.org next to it (you don't need to remove the newer one) and use `py -3.11` (Windows) or `python3.11` (Mac/Linux) in step 5.2.

---

## 5. Setup, step by step

### 5.1 Get the code and open a terminal in the folder

```bash
git clone https://github.com/sahilsnghai/candor-ml.git
cd candor-ml
```

### 5.2 Create a virtual environment

**Option A: with `uv` (recommended, fastest)**

The project ships with `pyproject.toml`, `.python-version` (3.11) and `uv.lock`, so one command installs the exact tested versions:

```bash
uv sync                  # downloads Python 3.11 if needed + installs everything
```

Then put `uv run` before every command (`uv run dvc repro`, `uv run python scripts/make_sample_data.py`), or activate the environment once with `source .venv/bin/activate` (Mac/Linux) or `.venv\Scripts\activate` (Windows) and use the commands as written below. **Skip 5.3** if you used uv.

> Don't use `uv add -r requirements.txt` in a fresh `uv init` project. `uv init` may pick Python 3.12+ and newer library versions that break PyCaret.

**Option B: with plain `pip` + `venv`**

> **Using `uv`? (recommended, much faster)** Skip 5.2 and 5.3 and run:
> ```bash
> uv sync                          # reads pyproject.toml + .python-version, installs Python 3.11 if needed
> uv sync --extra extra-models     # optional: + xgboost, catboost
> uv sync --extra tuning           # optional: + optuna
> ```
> Then put `uv run` in front of every command in this guide, e.g. `uv run dvc repro`,
> `uv run python scripts/make_sample_data.py`. Or activate once with `source .venv/bin/activate`
> (Mac/Linux) / `.venv\Scripts\activate` (Windows) and type commands normally.
>
> Don't use `uv add -r requirements.txt` in a project set to Python 3.12+. PyCaret needs **3.10 or 3.11**, and on newer
> versions `pmdarima` fails to build (`ModuleNotFoundError: No module named 'numpy'`). The included
> `.python-version` and `pyproject.toml` already pin 3.11.

**With plain pip:**

```bash
# Windows
py -3.11 -m venv venv
venv\Scripts\activate

# Mac / Linux
python3.11 -m venv venv
source venv/bin/activate
```

You should now see `(venv)` at the start of your terminal line. Activate it **every time** you open a new terminal.

### 5.3 Install the libraries (3–5 minutes)

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 5.4 Create the practice datasets

```bash
python scripts/make_sample_data.py
```

This creates `churn.csv`, `fraud.csv`, `house.csv`, `flowers.csv` and `data.csv` (a copy of churn) in `data/raw/`.

### 5.5 Start Git and DVC

```bash
git init
dvc init
dvc add data/raw
git add .
git commit -m "project start"
```

`dvc add data/raw` tells DVC to version the **whole raw folder**. Git stores only a tiny `data/raw.dvc` fingerprint file, not the big CSVs.

### 5.6 Run the pipeline

```bash
dvc repro
```

First run takes 1–3 minutes. You will see each stage print its progress and the model leaderboard.

### 5.7 Look at results

```bash
dvc metrics show                 # test scores
dvc dag                          # pipeline diagram in the terminal
```

Also open `reports/model_comparison.csv` and the images in `reports/plots/`.

### 5.8 Save this version

```bash
git add .
git commit -m "first model"
```

That's it. From now on the loop is: **edit `params.yaml` → `dvc repro` → check scores → commit if better.**

---

## 6. All parameters explained

Each block of `params.yaml` is explained below with: what it does, all allowed values, the default, and *why/when* to change it.

### 6.1 `base`

```yaml
base:
  task: classification
  random_state: 42
```

| Param | Values | Meaning | When to change |
|---|---|---|---|
| `task` | `classification`, `regression` | Type of problem | **Classification** if the target is a category (yes/no, A/B/C, 0/1). **Regression** if the target is a number you could average (price, age, sales). |
| `random_state` | any integer | Seed for all randomness (split, CV folds, model init) | Keep fixed so runs are comparable. Change it once at the end to check your result is stable and not luck. |

> **Tip:** a target with values `0/1` is still **classification**. A target like `rating 1–5` can be either: classification if you only care about the exact class, regression if "4 when the truth is 5" is better than "1 when the truth is 5".

### 6.2 `data`

```yaml
data:
  raw_path: data/raw/churn.csv
  target: churn
  test_size: 0.2
  stratify: true
  drop_columns: []
  drop_ids: true
  drop_duplicates: true
```

| Param | Values | Default | Meaning & reasoning |
|---|---|---|---|
| `raw_path` | path to CSV | — | Your data file. Keep it inside `data/raw/` so DVC tracks it. |
| `target` | column name | — | The column you want to predict. Must match the CSV header exactly (case-sensitive). |
| `test_size` | 0.1 – 0.3 | 0.2 | Fraction of rows locked away for the final test. **Small data (<1,000 rows):** 0.2–0.25 so the test has enough rows. **Big data (>100k):** 0.1 is plenty. |
| `stratify` | `true` / `false` | true | Keeps the same class % in train and test. **Always true for classification**, critical when classes are imbalanced. Ignored for regression. |
| `drop_columns` | list | `[]` | Columns to remove before anything else. Remove: **IDs** (customer_id, phone, name: the model memorises them) and **leaky columns** (anything known only *after* the outcome, like `refund_amount` when predicting fraud). Free text is handled by `free_text` below. |
| `drop_ids` | `true` / `false` | true | Leaves out **ID columns**: named like an ID (`id`, `*_id`, `uuid`, `email`, `phone`, `name`) or a code (one word, no spaces) that is different in every row. Decided on the training rows; the results list them. The model would otherwise memorise IDs (on the sample churn data, keeping `customer_id` took the exam AUC from 0.80 to 0.56). Whole numbers that differ in every row are kept (they can be measurements). Turn off only if a column named like an ID really describes the row. |
| `drop_duplicates` | `true` / `false` | true | Removes exact duplicate rows, checked on the **original** file before `drop_columns` (so two different passengers with the same age and class are not mistaken for duplicates once their names are dropped). Duplicates can land in both train and test and inflate scores. Turn off only if duplicates are real, separate events. |

Rows with an empty target are always removed (they can't be learned from).

```yaml
data:
  free_text: drop          # drop | use | keep
  sample_rows: null        # e.g. 20000 for a quick first look
  sensitive_columns: []    # e.g. [gender, age]: fairness report
```

| Param | Values | Default | Meaning & reasoning |
|---|---|---|---|
| `free_text` | `drop` / `use` / `keep` | drop | Columns of **sentences** (complaints, notes, descriptions) are found automatically, looking at the training rows only: text, about 30+ characters and 5+ words on average, and mostly different from row to row. As categories every sentence becomes a one-off value the model can't learn from. **drop**: remove them (noted in the results). **use**: turn them into word counts (TF-IDF, PyCaret `text_features`); worth it when words carry the signal ("refund", "cancel"). **keep**: old behaviour, treat as categories. Short unique text such as names isn't counted as free text; put those in `drop_columns`. |
| `sensitive_columns` | list of columns | `[]` | **Fairness report.** After training, the test (exam) scores are broken down per group of each column: rows, how often the group really is positive, how often the model says positive (selection rate), share of real cases caught (recall), and how often it is right when it flags (precision). Regression: average miss per group. Many-valued numbers (age) become 4 equal-size bands. Warnings when one group is flagged less than 4/5 as often as another, when recall differs by 10+ points, or when the average miss is 1.5x. Only groups with 50+ test rows (and 20+ real cases for recall) are compared; smaller ones are shown but marked "too few rows". The column is reported on **even if it is in `drop_columns`** (not a model input). Leaving it out doesn't make a model fair by itself: other columns (postcode, job title) can stand in for it. Whether a gap is acceptable is a human decision. |
| `sample_rows` | number ≥ 100 or `null` | null | **Quick look** on a random sample before the full run. Keeps the class balance (classification) and whole groups (`split: group`). On 284k credit-card rows, `sample_rows: 30000` gives a first answer in ~10 s instead of minutes. The test set is then smaller too, so scores are rough (the results say so). Remove it for the real run. |

### 6.2b How the test rows are picked, and the leakage check

```yaml
data:
  split: random          # random | group | time
  group_column: null     # needed when split: group
  time_column: null      # needed when split: time
  leakage_check: warn    # warn | drop | off
  leakage_threshold: 0.98
```

| Param | Values | Default | Meaning & reasoning |
|---|---|---|---|
| `split` | `random` / `group` / `time` | random | **random**: fine when every row is an independent case. **group**: your file has several rows per customer/patient/shop. All rows of one `group_column` value go to train **or** test, never both, and the cross-validation folds respect the groups too. Otherwise the model is tested on people it already knows and the score is too high. **time**: rows happen over time (sales, fraud, sign-ups). The oldest rows train, the newest `test_size` share is the test (cut between two dates: rows of the same date are never split, so the real share can differ a little; it is reported), and CV folds always train on the past and score on the future (`fold_strategy: timeseries`). |
| `group_column` | column name | — | Which rows belong together (e.g. `customer_id`). Used only for splitting; it is **not** a model input. |
| `time_column` | column name | — | A date, date-time, or number (year, epoch). Used only for ordering; **not** a model input. Several date formats in one column are fine (2024-01-08, 01/09/2024, Jan 10 2024). If up to 5% of the dates can't be read, those rows are removed (with a note); if more, the run stops and shows examples. |
| `dayfirst` | `true` / `false` | `false` | For dates like 03/04/2024: `true` = 3 April, `false` = 4 March (US order). Also used for forecast dates and the matching columns of joins. |
| `leakage_check` | `warn` / `drop` / `off` | warn | Scores every column **on its own** against the target (out-of-fold, on the training rows only). A column that alone almost perfectly predicts the answer is usually recorded *after* the outcome (`refund_amount` for fraud, `cancellation_date` for churn). `warn` prints a warning and shows it in the UI; `drop` removes such columns automatically. |
| `leakage_threshold` | 0.5 – 1 | 0.98 | Flag a column if it alone reaches this AUC (classification) or R² (regression). The strongest honest columns we have seen (credit-card fraud V14) reach ~0.95; real leaks score 0.99+. |

The result is saved in `data/processed/checks.json` and copied into `reports/summary.json` (`data_checks`).

### 6.2c Joining other files (`data.joins`)

Bring columns from other CSV files into your table by matching rows on shared columns: holidays by date, prices by date, store details by store number. Works for classification, regression and forecasts. In the UI: section **Add columns from other files** (you can upload the other file right there, without replacing your table).

```yaml
data:
  joins:
    - path: data/raw/store-sales/holidays_events.csv
      on: [date]                                     # column(s) in both files
      where: {locale: National, transferred: false}  # use only these rows of the other file
      columns: []                                    # bring no columns ([] = none, missing = all)...
      duplicates: first                              # two events on one day: keep the first
      indicator: is_national_holiday                 # ...only a 1/0 "had a match" column
      known_in_advance: true                         # forecasts: holidays are known ahead (may be a covariate)
    - path: data/raw/store-sales/oil.csv
      on: [date]
      fill: ffill                                    # no price on weekends: use the last known one
                                                     # not known in advance: forecasts use it as past-only
    - path: data/raw/store-sales/stores.csv
      on: [store_nbr]
      columns: [cluster]
      prefix: store_                                 # -> store_cluster
```

| Key | Values | Default | Meaning |
|---|---|---|---|
| `path` | file path (or an uploaded dataset id `ds_...` in the API) | – | The other CSV. Relative paths start at the project folder. |
| `on` | column or list | – | Matching column(s), present in both files. Matched as text, so `5` and `"5"` match. Plain `on:` works in YAML even though YAML reads it as `true`. |
| `columns` | list | all non-key columns | `[]` brings none (useful with `indicator`) |
| `where` | `{column: value}` | – | Keep only matching rows of the other file first (case- and type-insensitive) |
| `duplicates` | `error` / `first` / `last` / `sum` / `mean` / `count` | `error` | The other file has several rows for one key. `error` stops with an explanation instead of picking silently. `count` adds a column with the number of rows. |
| `indicator` | column name | – | New 1/0 column: did this row find a match? |
| `fill` | `none` / `ffill` / `zero` | `none` | Gaps after the join. `ffill`: the joined file's last known value on or before the row's date (dates compared as dates; with several matching columns, per value of the others, e.g. per store; rows before the first known value stay empty, never filled backwards; only the joined file is used, not other rows of your table). `zero`: 0 |
| `known_in_advance` | `true` / `false` | `false` | Forecasts only. `true` = you also know this file's values for the future days you forecast (holidays, planned promotions); only then can its columns be in `forecast.covariates`. `false` = its number columns are used as **past-only** information (history only, never future values), e.g. oil prices. A joined column in `covariates` without `known_in_advance: true` is refused before training. |
| `prefix` | text | – | Put before the new column names. A name that clashes with one of your columns is renamed automatically, with a note. |
| `how` | `left` / `inner` | `left` | `left` keeps every row; `inner` keeps only matched rows |

Your row count never changes with `left`. Joins run first in ingest, so the leakage check, the split and the data report all see the joined columns. Their paths are stored in `models/schema.json`, and **prediction joins the same files again** (CLI, CSV upload, `predict-rows`, models in use), unless the new rows already have the columns. `reports/manifest.json` records a fingerprint of each joined file. For DVC, list the joined files under `deps` of the ingest stage in `dvc.yaml`.

**Is the column known in time?** Store details and holidays are known in advance. Oil prices and daily transactions are not: using them for a forecast means you would need their future values (or a forecast of them).

### 6.3 `preprocess`

**Important:** every key in this block is passed straight to PyCaret's `setup()`. So you can add **any** option from the [PyCaret setup docs](https://pycaret.readthedocs.io/en/latest/api/classification.html#pycaret.classification.setup), not only the ones below. Delete a key to use PyCaret's default.

PyCaret learns all preprocessing **from the training folds only** and applies the same steps to validation/test data. There is no data leakage, and the steps are saved inside `model.pkl`.

#### a) Missing values

| Param | Values | Default | Reasoning |
|---|---|---|---|
| `imputation_type` | `simple`, `iterative`, `null` | `simple` | `simple` = fill each column on its own (fast, usually enough). `iterative` = predict each missing value from the other columns (better when >10% missing and columns are related, but slower). `null` = do nothing (only if your data has no missing values or the model handles them, e.g. lightgbm). |
| `numeric_imputation` | `mean`, `median`, `mode`, `knn`, `drop`, `zero`, or a number | `median` | `mean`: normal-shaped columns. **`median`: skewed columns or outliers (salary, price, amount)**, the safest default. `knn`: copy from the 5 most similar rows (good, slower). `zero`: when missing truly means 0 (e.g. "number of complaints"). `drop`: remove rows (only if very few). |
| `categorical_imputation` | `mode`, `drop`, or any text | `mode` | `mode` = most frequent value. Use a text like `"unknown"` when "missing" itself carries meaning (customer refused to answer). |

**Examples:**
```yaml
# salary column with outliers and 8% missing
numeric_imputation: median

# columns strongly related (height, weight, age), 20% missing
imputation_type: iterative

# missing payment_method probably means "not set up"
categorical_imputation: unknown
```

#### b) Categorical encoding

| Param | Values | Default | Reasoning |
|---|---|---|---|
| `max_encoding_ohe` | integer | 25 | Text columns with ≤ this many unique values get **one-hot** encoding (one 0/1 column per value). Columns with more unique values (city names, product codes) get **target encoding** (replaced by the average target for that value), which avoids creating hundreds of columns. |
| `categorical_features` | list of columns | auto | Force columns to be treated as categories. Useful for **numeric codes** like `pincode`, `store_id`, `zip`. |
| `numeric_features` | list | auto | Force columns to be numeric. |
| `ordinal_features` | dict | none | For ordered categories: `{size: [small, medium, large]}`. The order is then preserved (0,1,2). |
| `ignore_features` | list | none | Same as `data.drop_columns` but inside PyCaret. |
| `date_features` | list | auto | Date columns are split into day / month / year / weekday automatically. |

**Examples:**
```yaml
max_encoding_ohe: 10                       # fewer one-hot columns
categorical_features: [store_id, pincode]  # numbers that are really labels
ordinal_features:
  education: [school, graduate, postgraduate, phd]
```

#### c) Scaling (normalize)

| Param | Values | Default | Reasoning |
|---|---|---|---|
| `normalize` | `true` / `false` | true | Puts all numeric columns on a similar range. **Required** for distance/gradient models: `lr`, `knn`, `svm`, `ridge`, `lasso`, `mlp`. **Not needed** (but harmless) for tree models: `dt`, `rf`, `et`, `lightgbm`, `xgboost`, `catboost`. Keep `true` when comparing a mix. |
| `normalize_method` | `zscore`, `minmax`, `maxabs`, `robust` | `zscore` | `zscore` → mean 0, std 1 (general default). `minmax` → 0 to 1 (good for knn, neural nets). `maxabs` → -1 to 1, keeps zeros (sparse data). **`robust` → uses median & IQR, best when columns have outliers** (amounts, incomes). |

#### d) Transformation

| Param | Values | Default | Reasoning |
|---|---|---|---|
| `transformation` | `true` / `false` | false | Reshapes skewed columns to look more like a bell curve. Helps **linear models and knn** when you have long-tailed columns (income, transaction amount, views). Little effect on tree models. |
| `transformation_method` | `yeo-johnson`, `quantile` | `yeo-johnson` | `yeo-johnson` works with negative values too. `quantile` forces a normal shape, very strong and good for heavy outliers, but can distort small datasets. |

For regression you can also transform the **target**: `transform_target: true` (helps when prices/sales are very skewed).

#### e) Outliers

| Param | Values | Default | Reasoning |
|---|---|---|---|
| `remove_outliers` | `true` / `false` | false | Removes rows whose **feature values** look unusual, from **training only** (Isolation Forest on the input columns; the target column is not checked). Use when some rows have broken inputs (area typed with extra zeros). Don't use for fraud/anomaly problems: the outliers *are* what you want to find! For a wrong/extreme **target**, clean the CSV or use `transform_target: true` and the `huber` model. |
| `outliers_threshold` | 0.01 – 0.1 | 0.05 | Fraction of rows to remove. Start small (0.01–0.02). |

#### f) Feature engineering & selection

| Param | Values | Default | Reasoning |
|---|---|---|---|
| `remove_multicollinearity` | `true` / `false` | false | If two columns are almost the same (e.g. `area_sqft` and `area_sqm`), drop one. Makes linear model coefficients stable and readable. |
| `multicollinearity_threshold` | 0.7 – 0.99 | 0.9 | Correlation above which one column is dropped. |
| `polynomial_features` | `true` / `false` | false | Adds squares and pairwise products (a², a×b). Lets **linear** models learn curves and interactions. Can explode the column count, so pair it with `remove_multicollinearity`. ⚠ **Cannot be combined with `feature_selection` or `remove_outliers`** (PyCaret 3.x bugs; the pipeline stops with a clear message). |
| `polynomial_degree` | 2, 3 | 2 | 3 grows very fast, rarely worth it. |
| `feature_selection` | `true` / `false` | false | Keep only the most useful columns. Helps when you have **many columns** (50+), many weak ones, or after polynomial features. Faster training, less overfitting. |
| `feature_selection_method` | `classic`, `univariate`, `sequential` | `classic` | `classic` = based on model feature importance (good default). `univariate` = statistical test per column (fastest). `sequential` = add/remove one column at a time (best but slowest). |
| `n_features_to_select` | fraction (0–1) or integer | 0.2 | `0.5` = keep 50% of columns; `10` = keep exactly 10. |
| `pca` | `true` / `false` | false | Compresses many numeric columns into fewer "components". Use for **hundreds of correlated numeric columns** (sensor, pixel, gene data). Downside: you lose readable feature names. |
| `pca_components` | fraction or integer | — | `0.95` = keep enough components to explain 95% of the information. |
| `low_variance_threshold` | number or null | null | Drop columns that are almost constant (e.g. `0` to drop totally constant columns). |
| `rare_to_value` | 0–1 or null | null | Group rare categories (e.g. `0.01` = categories with <1% of rows become "rare"). Good for messy text columns with many one-off values. |

#### g) Class imbalance (classification only)

| Param | Values | Default | Reasoning |
|---|---|---|---|
| `fix_imbalance` | `true` / `false` | false | Turn on when the minority class is **below ~20%** (fraud, churn, disease). Applied only inside the training folds; test data is never resampled. |
| `fix_imbalance_method` | `SMOTE`, `RandomOverSampler`, `RandomUnderSampler`, `ADASYN` | `SMOTE` | `SMOTE`: creates new synthetic minority rows by mixing neighbours (best general choice). `RandomOverSampler`: copies minority rows (simple; risk of overfitting). `RandomUnderSampler`: deletes majority rows (fast, for very big data, but throws data away). `ADASYN`: like SMOTE but focuses on hard cases. |

This key is automatically removed when `task: regression`.

**Alternatives to SMOTE:** use `class_weight: balanced` inside `tune.custom_grid` (example 08), or simply sort by `F1`/`AUC` instead of `Accuracy`.

### 6.4 `compare` and metrics

```yaml
compare:
  models: [lr, dt, rf, et, lightgbm]
  exclude: []
  sort_metric: F1
  fold: 5
  budget_time: null
```

| Param | Values | Default | Reasoning |
|---|---|---|---|
| `models` | list of model IDs (see 6.5), or `null` | — | The models to race against each other. `null` = all available models (slow, but good for a first look). |
| `exclude` | list of IDs | `[]` | Used only when `models: null`. Skip slow ones (`gpc`, `mlp`, `svm` on big data). |
| `sort_metric` | see tables below | — | The metric that decides the **winner**, and what tuning tries to improve. Your most important choice! |
| `fold` | 3 – 10 | 5 | Cross-validation folds. Data is split into K parts; each model trains K times, each time tested on a different part. **More folds = more reliable but slower.** Small data (<1,000 rows): 10. Big data (>100k): 3. |
| `budget_time` | minutes or `null` | null | Stop the comparison after N minutes. Handy with `models: null`. |

#### Classification metrics (`sort_metric`)

| Metric | Means | Use when |
|---|---|---|
| `Accuracy` | % of correct predictions | Classes are **balanced** (e.g. 50/50, 33/33/33). Misleading on imbalanced data. |
| `AUC` | How well the model ranks positives above negatives (0.5 = random, 1 = perfect) | You'll use the **probability** and pick your own threshold later; good general metric for imbalance. |
| `Recall` | Of all real positives, how many did we catch | **Missing a positive is costly**: disease, fraud, safety defects. |
| `Prec.` | Of everything we flagged, how many were right | **False alarms are costly**: spam filter deleting real mail, flagging honest customers. |
| `F1` | Balance of Precision and Recall | Imbalanced data and you care about both. **Good default for imbalanced problems.** |
| `Macro F1` | F1 per answer, averaged with equal weight | 3+ answers where the rare ones matter. Plain `F1` with 3+ answers is weighted by how common each answer is, so a model that never predicts a 2% answer can still score 0.97; Macro F1 shows it. The exam reports both (`f1`, `f1_macro`). |
| `Kappa` / `MCC` | Accuracy corrected for chance | Strong single-number score for imbalanced data. MCC is considered one of the most honest. |

#### Regression metrics (`sort_metric`)

| Metric | Means | Use when |
|---|---|---|
| `MAE` | Average absolute error, in the target's unit ("off by ₹2.1 lakh on average") | Easy to explain; treats all errors equally; robust to outliers. |
| `RMSE` | Like MAE but **big errors are punished more** | Big mistakes are much worse than small ones (e.g. stock planning). Most common default. |
| `MSE` | RMSE squared | Rarely needed directly. |
| `R2` | % of the target's variation explained (1 = perfect, 0 = no better than the average) | Quick overall "how good" number. Higher is better. |
| `RMSLE` | Error on log scale | Target spans a huge range (₹1k to ₹1cr) and you care about **% error**, not absolute error. |
| `MAPE` | Average % error | Business reporting ("5% off on average"). Breaks when real values are near 0. |

> Metrics where lower is better (MAE, RMSE, ...) are handled automatically; PyCaret knows the direction.

### 6.5 Model list

Use these IDs inside `compare.models`. Models marked ⚙ need an extra `pip install`.

#### Classification

| ID | Model | Strength | Needs scaling | Speed | Use when |
|---|---|---|---|---|---|
| `lr` | Logistic Regression | Simple, explainable, strong baseline | Yes | ⚡⚡⚡ | Always include as baseline; regulated domains (bank, health) |
| `ridge` | Ridge Classifier | Linear, very fast | Yes | ⚡⚡⚡ | Many columns, need speed |
| `knn` | K Nearest Neighbors | No training, local patterns | **Yes** | slow on big data | Small data (<10k rows), few columns |
| `nb` | Naive Bayes | Extremely fast | No | ⚡⚡⚡ | Text-like / count data, very fast baseline |
| `dt` | Decision Tree | Readable if/else rules | No | ⚡⚡⚡ | Need to *show* the rules; usually overfits alone |
| `svm` | Linear SVM | Good with many columns | Yes | ⚡⚡ | Wide data (many columns) |
| `rbfsvm` | SVM (RBF kernel) | Curved boundaries | **Yes** | slow > 10k rows | Small-medium, complex data |
| `rf` | Random Forest | Robust, little tuning needed | No | ⚡⚡ | Strong all-rounder for tabular data |
| `et` | Extra Trees | Like rf, more random, faster | No | ⚡⚡⚡ | Same as rf; often similar score, quicker |
| `ada` | AdaBoost | Classic boosting | No | ⚡⚡ | Simple boosting baseline |
| `gbc` | Gradient Boosting (sklearn) | Accurate | No | ⚡ | Small-medium data |
| `lightgbm` | LightGBM | **Top accuracy + speed** | No | ⚡⚡⚡ | Default "best" model for tabular data, big data |
| `xgboost` ⚙ | XGBoost | Top accuracy, very popular | No | ⚡⚡ | Competitions, general purpose |
| `catboost` ⚙ | CatBoost | **Best with many text/category columns** | No | ⚡ | Lots of categorical columns |
| `lda` / `qda` | Discriminant Analysis | Fast statistical models | Yes | ⚡⚡⚡ | Numeric, roughly normal data |
| `mlp` | Neural Network | Complex patterns | **Yes** | slow | Rarely beats boosting on tabular |
| `gpc` | Gaussian Process | Uncertainty | Yes | very slow | Tiny data only |
| `dummy` | Always predicts the majority class | — | — | — | A "zero-skill" reference: your model must beat this |

#### Regression

| ID | Model | Use when |
|---|---|---|
| `lr` | Linear Regression | Baseline; relationships are roughly straight-line |
| `ridge` | Ridge (L2) | Linear + many related columns |
| `lasso` | Lasso (L1) | Linear + auto-removes useless columns (sets them to 0) |
| `en` | Elastic Net | Mix of ridge + lasso |
| `lar`, `llar`, `omp`, `br`, `ard`, `par`, `huber` | Other linear variants | `huber` is robust to outliers; `br` gives uncertainty |
| `knn` | KNN Regressor | Small data, local patterns |
| `dt` | Decision Tree | Readable rules |
| `rf`, `et` | Random Forest / Extra Trees | Strong all-rounders |
| `ada`, `gbr` | AdaBoost / Gradient Boosting | Boosting |
| `lightgbm` | LightGBM | Best default for accuracy + speed |
| `xgboost` ⚙, `catboost` ⚙ | | Same reasons as classification |
| `svm`, `kr` | SVR / Kernel Ridge | Small data, curved relations |
| `mlp` | Neural Net | Rarely needed |
| `dummy` | Predicts the mean | Reference baseline |

**Recommended starting lists:**
```yaml
# classification
models: [lr, dt, rf, et, lightgbm]                 # fast + strong (default)
models: [lr, rf, lightgbm, xgboost, catboost]      # best accuracy (pip install xgboost catboost)
models: [lr, knn, nb, svm, rf]                     # small dataset (<1k rows)

# regression
models: [lr, ridge, lasso, rf, et, lightgbm]
models: [huber, rf, lightgbm]                      # outlier-heavy data
```

### 6.5b `compare.model_params` (optional): fixed settings per model

By default every model uses sensible built-in settings, which is the best place to start. Use `model_params` when you want to **fix** a setting yourself, e.g. "Random Forest must use 500 trees".

```yaml
compare:
  models: [rf, lightgbm, lr]
  model_params:                       # leave it out, or {}, to use built-in settings
    rf: {n_estimators: 500, max_depth: 10, class_weight: balanced}
    lightgbm: {learning_rate: 0.05, num_leaves: 63}
    # lr has no entry -> built-in settings
```

**How it affects the run:**

| Step | Effect |
|---|---|
| Compare | Each listed model is trained with your settings. The leaderboard shows "(custom)" next to it. |
| Tune | Your settings stay **fixed**. Tuning only searches the remaining settings. If you fixed every tunable setting, tuning is skipped. |
| Ensemble / final model | Built from the models with your settings. |
| Results | "Your settings" is shown for the winning model. |

**Rules:**
- A model in `model_params` must also be in `compare.models`, or the run is rejected with a clear message.
- Setting names are the real library names (`n_estimators`, not "trees"). A wrong name stops the run and lists every valid name for that model. For LightGBM, XGBoost and CatBoost this is checked before training starts, with a "did you mean" hint (`num_leavs` → `num_leaves`); their documented aliases are accepted (LightGBM: `feature_fraction`, `min_data_in_leaf`, …; XGBoost: `eta`, `lambda`, `alpha`, …). Before, LightGBM and XGBoost silently ignored a misspelt name.
- `null` means "no limit" / "none" (e.g. `max_depth: null`).

**In the UI:** section **4. Models and score → Model settings (optional)**, switch **on**. Each ticked model gets its own box with its main settings. Every setting comes with a plain explanation and what happens when you raise or lower it. Leave a box empty to keep the default. Tick **Show advanced options** to get an "Other settings (JSON)" box per model for any setting not listed.

**The most useful settings and what they change:**

| Model(s) | Setting | Default | ↑ Higher | ↓ Lower |
|---|---|---|---|---|
| rf, et, gbc, gbr, ada, lightgbm | `n_estimators` (number of trees) | 100 (ada: 50) | Steadier, slightly better, slower | Faster, less stable |
| rf, et, dt, gbc, gbr | `max_depth` | no limit (gbc/gbr: 3) | Finer detail, risk of overfitting | Simpler, generalises better, may miss patterns |
| rf, et, dt, gbc, gbr | `min_samples_leaf` | 1 | Smoother, good for noisy data | Learns tiny groups (and noise) |
| rf, et | `max_features` | sqrt (regression: all) | Stronger but similar trees | More varied trees, faster |
| lr, rf, et, dt, lightgbm, ridge, rbfsvm | `class_weight` | none | `balanced`: catches more of the rare class, more false alarms | – |
| lightgbm, gbc, gbr, ada | `learning_rate` | 0.1 (ada: 1.0) | Learns faster, may overshoot | More careful; needs more trees |
| lightgbm | `num_leaves` | 31 | More complex patterns, overfits faster | Safer for small data |
| lightgbm | `min_child_samples` | 20 | Smoother | Learns from tiny groups |
| lightgbm | `feature_fraction` / `bagging_fraction` (+ `bagging_freq` > 0) | 1.0 | Uses all columns / rows | More variety, less overfitting |
| lightgbm | `reg_alpha`, `reg_lambda` | 0 | Simpler, smoother | More freedom |
| lr, rbfsvm, svm (regression) | `C` | 1.0 | Fits data more closely, may overfit | More cautious |
| ridge, lasso, en, svm, mlp | `alpha` | 1.0 (svm/mlp: 0.0001) | More cautious, may underfit | Follows data closely, may overfit |
| en | `l1_ratio` | 0.5 | Drops more columns (like Lasso) | Keeps all columns (like Ridge) |
| huber | `epsilon` | 1.35 | Behaves like normal linear regression | Ignores extreme values more |
| knn | `n_neighbors` | 5 | Smoother, more stable | Very local, sensitive to noise |
| knn | `weights` | uniform | `distance`: closer neighbours count more | – |

**Tips:**
- Change one or two settings at a time and compare with `dvc exp run -S ...` or "Run again with changes".
- Lower `learning_rate` → raise `n_estimators` (e.g. 0.05 with 500 trees).
- If train (cross-validation) scores are much higher than the test scores, the model is overfitting: lower `max_depth` / `num_leaves`, or raise `min_samples_leaf` / `min_child_samples`.
- From the command line, edit `model_params` in `params.yaml` and run `dvc repro` (or `dvc exp run` to keep each try as an experiment).

### 6.6 `tune`

Tuning searches for better **hyperparameters** (settings like tree depth or learning rate) for the winning model, using the same cross-validation.

```yaml
tune:
  enabled: true
  n_iter: 20
  top_n: 1
  time_limit: null
  search_library: scikit-learn
  search_algorithm: random
  choose_better: true
  custom_grid: null
```

| Param | Values | Default | Reasoning |
|---|---|---|---|
| `enabled` | `true` / `false` | true | Turn off for fast debugging, or when using `ensemble` (saves time). |
| `n_iter` | 10 – 100 | 20 | How many parameter combinations to try **per model**. Each one = `fold` trainings. 20 is a good balance; 50+ for final models. |
| `top_n` | 1 – 5 | 1 | Tune the best N models from the comparison, then keep whichever is best **after** tuning. When the top models are close (on Titanic LightGBM and RF were 0.0001 apart), the runner-up can win after tuning. Each extra model costs about as much time again. The results page shows before/after for each. |
| `time_limit` | minutes or `null` | null | Budget for all tuning together. Each try is estimated to take as long as that model took in the comparison; tries are cut to fit, and a model is skipped if fewer than 2 fit. An estimate, not a hard stop. |
| `search_library` | `scikit-learn`, `optuna`, `scikit-optimize` | `scikit-learn` | `optuna` is smarter (learns from previous tries) and usually finds better params with the same `n_iter`. Needs `pip install optuna`. |
| `search_algorithm` | scikit-learn: `random`, `grid` · optuna: `tpe`, `random` | `random` | `random` samples combinations: efficient for big spaces. `grid` tries **every** combination of `custom_grid`: only for small grids. `tpe` (optuna) is guided search. |
| `choose_better` | `true` / `false` | true | If the tuned model scores **worse** than the original (it happens!), keep the original. Keep `true`. The comparison uses the same CV scores as the leaderboard. |
| `custom_grid` | dict or `null` | null | Your own search space. `null` = PyCaret's built-in sensible space for each model. |

**How to write a `custom_grid`.** Keys are the model's parameter names (the sklearn/lightgbm names). Only works reliably when you know which model will win, so put **one model** in `compare.models`, or check the leaderboard first.

```yaml
# Random Forest (rf / et)
custom_grid:
  n_estimators: [100, 300, 500]     # more trees = more stable, slower
  max_depth: [4, 8, 12, null]       # null = unlimited depth
  min_samples_leaf: [1, 5, 10]      # bigger = smoother, less overfit
  max_features: [sqrt, log2]
  class_weight: [null, balanced]    # classification only

# LightGBM
custom_grid:
  n_estimators: [200, 500, 1000]
  learning_rate: [0.01, 0.05, 0.1]  # smaller + more trees = usually better
  num_leaves: [15, 31, 63]          # main complexity knob
  min_child_samples: [10, 20, 50]
  subsample: [0.7, 0.9, 1.0]
  colsample_bytree: [0.7, 0.9, 1.0]

# XGBoost
custom_grid:
  n_estimators: [200, 500]
  learning_rate: [0.03, 0.1]
  max_depth: [3, 5, 7]
  subsample: [0.8, 1.0]
  colsample_bytree: [0.8, 1.0]

# Logistic Regression
custom_grid:
  C: [0.01, 0.1, 1, 10]             # smaller C = stronger regularization
  class_weight: [null, balanced]

# KNN
custom_grid:
  n_neighbors: [3, 5, 7, 11, 15]
  weights: [uniform, distance]

# Decision Tree
custom_grid:
  max_depth: [3, 5, 8, 12]
  min_samples_split: [2, 10, 20]
  criterion: [gini, entropy]        # regression: [squared_error, absolute_error]

# Ridge / Lasso (regression)
custom_grid:
  alpha: [0.01, 0.1, 1, 10, 100]
```

### 6.6b `threshold`: the yes/no cut-off

Two-class models give every row a chance (e.g. "23% fraud"). Normally "yes" means chance ≥ 50%. When "yes" is rare, 50% is almost always the wrong cut-off. In the credit-card data the default cut-off made the model raise 93 false alarms for every 100 alarms in one run.

```yaml
threshold:
  optimize: true      # find the best cut-off
  metric: auto        # auto | F1 | F2 | F0.5 | MCC | Kappa | Accuracy | Balanced Accuracy
  value: null         # or fix it yourself, e.g. 0.3
  max_rows: 100000    # rows used for the search
```

How it works: after the final model is built, it is re-trained on K folds of the **training** rows to get an honest out-of-fold chance for every training row. Every cut-off from 0.01 to 0.99 is tried. The best one by `metric` is used only if **all** of these hold, otherwise 50% stays:
- the model has real skill: in cross-validation it clearly beats the dummy model that always gives the most common answer (AUC at least 0.02 higher, and a better sort metric). A model without skill would only end up saying "yes" to everyone; the results then show a red **No real skill** warning;
- it beats 50% by more than 0.005;
- 50% is not itself among the near-best cut-offs (`good_range`: the cut-offs around the best one that score within 0.01 of it);
- choosing a cut-off also pays off on rows that did **not** choose it: the out-of-fold rows are split into random halves (keeping the share of "yes"), a cut-off is chosen on one half and must beat 50% on the other half, both ways, in at least 80% of 100 tries (`gain_share`; 80% was set by simulation: with no real skill the cut-off then moves in about 1 in 10 data sets, while a large real gain on very rare answers, like credit-card fraud, still passes). On small or weak data a cut-off can win by luck on the rows that picked it; this check sees through that. (Before v0.6 the check re-sampled the same rows that picked the cut-off, which was too optimistic.) On Titanic this keeps 50%.

 The **test set is never used** for this, so the test score stays honest. The cut-off is stored in `models/schema.json` and used by `evaluate.py`, `predict.py` and the API. `reports/summary.json` also shows what the test scores would have been at 50% (`test_scores_at_50pct`).

| `metric` | Use when |
|---|---|
| `auto` | Follows `compare.sort_metric`: Recall → F2, Prec. → F0.5, MCC/Kappa/Accuracy → same, otherwise F1 |
| `F1` | Missing a case and a false alarm are about equally bad |
| `F2` | Missing a real case is worse (fraud, disease, failures) |
| `F0.5` | A false alarm is worse (blocking good customers) |
| `MCC` / `Balanced Accuracy` | Very imbalanced data, want an all-round view |

The results page shows the chosen cut-off, the range of cut-offs that scored almost the same, how often the gain held up, and the test scores at 50% for comparison. Multi-class and regression ignore this section.

### 6.7 `ensemble`

Combining models often beats the best single model by a little.

```yaml
ensemble:
  method: none
  top_n: 3
```

| `method` | What it does | When to use |
|---|---|---|
| `none` | Use the single best (tuned) model | Default; simplest and easiest to explain |
| `blend` | Takes the top `top_n` models from the leaderboard and **averages** their predictions (soft voting) | Top models are different types (e.g. lr + rf + lightgbm) with close scores |
| `stack` | Top `top_n` models make predictions; a **meta-model** (logistic/linear regression) learns how to combine them | Usually the strongest; slower; harder to explain |
| `bagging` | Trains many copies of the best model on random samples and averages them | Best model is unstable (`dt`, `knn`) |
| `boosting` | Trains copies of the best model one after another, each fixing the last one's mistakes | Best model is weak/simple; not for models that are already boosted (lightgbm, xgboost) |

| Param | Values | Meaning |
|---|---|---|
| `top_n` | 2 – 5 | Number of models to combine for `blend`/`stack`. 3 is a good default. |

`choose_better` is always on: if the ensemble isn't better than the single model, the single model is kept.

### 6.8 `reports`

```yaml
reports:
  plots: [feature, confusion_matrix]
```

Plots are saved as PNG files in `reports/plots/`. If a plot doesn't fit the winning model, it is skipped with a note (no crash). Use `[]` for no plots (faster).

| Plot ID | Task | Shows |
|---|---|---|
| `feature` | both | Which columns matter most (needs tree or linear model) |
| `confusion_matrix` | classif. | Correct vs wrong per class |
| `auc` | classif. | ROC curve |
| `pr` | classif. | Precision-Recall curve (better than ROC for imbalanced data) |
| `threshold` | classif. (binary) | How precision/recall change with the decision threshold |
| `class_report` | classif. | Precision/recall/F1 per class as a heatmap |
| `calibration` | classif. | Are the predicted probabilities trustworthy? |
| `decision_boundary` | classif. | 2-D picture of how the model separates classes |
| `learning` | both | Would more data help? |
| `residuals` | regr. | Errors vs predictions (look for patterns = problem) |
| `error` | regr. | Predicted vs actual scatter |
| `cooks` | regr. | Influential rows / outliers |
| `vc` | both | Validation curve for one parameter |

---

### 6.9 `forecast`: predict the next values over time

Set `base.task: forecast` when your rows are measurements over time (daily sales per shop, hourly energy use) and you want the **coming** steps. Install the extra first (PyTorch + AutoGluon + TimesFM, ~1 GB):

```bash
uv sync --extra timeseries
```

```yaml
base:
  task: forecast
data:
  raw_path: data/raw/sales.csv
  target: sales
forecast:
  time_column: date
  id_column: shop                 # several series in one file; a list = one series per combination,
                                  #   e.g. [store_nbr, family]; null = one series
  horizon: 14                     # 14 steps ahead (days, if the data is daily)
  freq: null                      # detected; or D, W, MS, h, B, QS, YS
  models: [seasonal_naive, ets, lightgbm, chronos_bolt_small, timesfm3]
  metric: MASE                    # MASE | MAE | RMSE | RMSLE | MAPE | WQL
  covariates: [promo]             # number columns known in advance
  aggregate: mean                 # duplicate series+time rows: mean | sum | last
  backtest_windows: 2
  ensemble: true
  time_limit: null                # minutes
```

**How it works.**
1. **Ingest:** one row per series per time step. The frequency is detected; when a few dates are missing (e.g. shops closed on Christmas) the most common step between dates is used, with a note. Gaps are filled, and series too short for the backtests are left out (with a note). The **last `horizon` steps of every series** are the exam.
2. **Train:** [AutoGluon](https://auto.gluon.ai) races the chosen models on `backtest_windows` past periods **inside the training part**, so the exam is never used to choose. It keeps the best model or a weighted team (`ensemble`).
3. **Evaluate:** forecasts the exam steps and reports MAE, RMSE, MAPE, MASE, RMSLE (when no value is negative) and **coverage** (share of real values inside the 80% range). It also compares against "repeat the last season" and draws `reports/exam_plots/forecast.png` (shown after the exam is revealed). MASE is per series, the same definition AutoGluon uses to pick the winner.
4. **Predict:** `python src/predict.py --input history.csv` forecasts the `horizon` steps after the end of the history: `series, timestamp, prediction, low, high` (low/high = 10%/90%). With `covariates`, add the future rows with the target empty and the planned values filled in.

**Models** (`forecast.models`):

| Group | Ids | Notes |
|---|---|---|
| Yardsticks | `seasonal_naive`, `naive` | Keep `seasonal_naive`: every model should beat it |
| Classic statistics (per series) | `ets`, `auto_ets`, `auto_ces`, `theta`, `dynamic_theta`, `arima`, `npts` | Fast on CPU, strong on clean regular data |
| Many zeros (intermittent demand) | `croston`, `adida`, `imapa` | Spare parts, rare products |
| Machine learning across series | `lightgbm`, `direct_lightgbm`, `per_step_lightgbm` | Learn from all series together; use covariates |
| Neural networks trained on your data | `deepar`, `tft`, `patchtst`, `tide`, `dlinear`, `feedforward`, `wavenet` | Need many / long series; slower |
| Zero-shot foundation models (no training) | `chronos_bolt_tiny/small/base`, `chronos2_small`, `chronos2` (Amazon), `toto2_small`, `toto2` (Datadog), `timesfm3` (Google) | Pre-trained on billions of time points; download once from Hugging Face (Chronos-Bolt small ~200 MB, TimesFM 3 ~1.3 GB; ahead of time: `python scripts/download_models.py`), then runs make no network calls. Your data is never sent anywhere |

**TimesFM 3** (Google, 330M parameters, `google/timesfm-3.0-pytorch`) is **for non-commercial use only**: Google licenses its weights for non-commercial, non-production use (testing, research, learning), so it is not in the defaults and a run that uses it shows a warning (see [docs/THIRD_PARTY.md](THIRD_PARTY.md)). It is not part of AutoGluon. `src/forecast_models.py` wraps it as an AutoGluon model, so it races and joins teams like the others. It uses `covariates` natively ("past-future covariates") and gives 9 quantiles, from which the 80% range is taken.

Example (3 shops, 200 days, a promo column, 15 models, `time_limit: 15`, CPU, 200 s): the weighted team scored MASE 0.44, TimesFM 3 0.49, LightGBM per step 0.59, TiDE 0.92, ETS 0.98 and "repeat the last season" 1.08. On the exam it was off by 2.8 sales on average, where repeating the last season was off by 8.2. MASE below 1 means smaller misses than repeating the previous season made in each series' own history; the exam comparison with "repeat the last season" is reported separately.

The UI hides the classification/regression sections for forecasts and shows a **Forecast settings** section. The date column is picked automatically; **Series columns** is a multi-column picker.

A full real-data config: [`examples/store_sales.yaml`](../examples/store_sales.yaml) (Kaggle Store Sales: 3 million rows, 1,782 series of store + product family, 16 days, `onpromotion`, RMSLE), and [`examples/store_sales_joined.yaml`](../examples/store_sales_joined.yaml) with national holidays and oil prices joined from the competition's other files (section 6.2c).

**Checks that protect forecasts.**
- **One column, one role:** a column can't be both a series column and a known-in-advance column; the UI pickers exclude each other.
- **Wrong series columns:** a loud warning when more than 20% of rows had to be combined, more than 30% of time steps are empty, or series stop at different dates. This usually means a column like a promotion count was chosen as a series column.
- **Wrong frequency:** a "How often" finer than the dates (e.g. hourly for daily data) is refused in the first step, with the right frequency named. If no model can be scored on the backtests, training stops with an explanation.
- **Duplicate models:** `auto_ets` is the same model as `ets` in AutoGluon 1.6, so it is raced only once.

**Store Sales results** (laptop CPU, test = 2017-07-31 to 08-15). With the **default models** (seasonal naive, ETS,
LightGBM, Chronos-Bolt small): RMSLE **0.457**, about **23% better** than repeating last season (last week), 6 minutes.
Adding **TimesFM 3** (opt-in, non-commercial license) as in `examples/store_sales.yaml`: RMSLE **0.409** with `onpromotion` only, **0.410** with national holidays (known in advance) and oil prices (past-only) joined (no gain: the test days have no national holiday, and promotions already explain most changes); both about 30% better than repeating last week, 8 and 12 minutes on a laptop CPU, TimesFM 3 the best single model. Step-by-step UI walkthrough, including forecasting Kaggle's real test days: [`docs/HELP.md`](HELP.md) section 12.5.

## 7. Examples

Ready-made configs in `examples/`. Each file has comments at the top explaining **why** each choice was made. To use one:

```bash
# Windows
copy examples\03_fraud_imbalanced.yaml params.yaml
# Mac/Linux
cp examples/03_fraud_imbalanced.yaml params.yaml

dvc repro
dvc metrics show
```

| # | File | Problem | Key ideas | Run time* |
|---|---|---|---|---|
| 01 | `01_churn_basic.yaml` | Binary classification | Standard setup, F1, tuning | ~2 min |
| 02 | `02_fast_debug.yaml` | Binary classification | 2 models, 3 folds, no tuning: check things work | ~15 s |
| 03 | `03_fraud_imbalanced.yaml` | 2.5% fraud | SMOTE, robust scaling, transformation, PR curve | ~5 min |
| 04 | `04_house_regression.yaml` | Regression | Outlier removal, linear vs tree models, RMSE | ~2 min |
| 05 | `05_house_feature_engineering.yaml` | Regression | Polynomial features + multicollinearity removal + target transform, MAE | ~2 min |
| 06 | `06_flowers_multiclass.yaml` | 3-class, tiny data | knn/svm/nb, 10 folds, Accuracy | ~30 s |
| 07 | `07_ensemble_stack.yaml` | Binary classification | Stack top 3 models, AUC | ~2 min |
| 08 | `08_custom_tuning_grid.yaml` | Binary classification | Your own grid search for rf | ~3 min |
| 09 | `09_try_all_models.yaml` | Binary classification | All models, time budget | ~3 min |
| store sales | `examples/store_sales.yaml`, `examples/store_sales_joined.yaml` | Forecast, 1,782 series | Real Kaggle data, covariates, joins, foundation models | 8–12 min |
| kaggle | settings in [`docs/HELP.md`](HELP.md) section 12 | Titanic, Telco churn, credit-card fraud, … | Real Kaggle data with **our results** to compare against | 1–7 min |

\*On a normal laptop; varies.

### Example walk-throughs

**Example 01: "Will the customer leave?"**
Churn data has ~20% "yes". We sort by `F1` (not Accuracy, because predicting "no" for everyone already gives 80%). Mean/mode imputation fills the 5% missing values. Five models from different families race; the winner gets 20 rounds of random tuning.

Things to try next:
```bash
dvc exp run -S compare.sort_metric=Recall        # catch more churners
dvc exp run -S preprocess.fix_imbalance=true     # SMOTE
dvc exp run -S preprocess.numeric_imputation=mean
```

**Example 03: "Is this transaction fraud?"**
Only ~2.5% of rows are fraud. Without help, models learn "always say not fraud". We turn on SMOTE, use `robust` scaling and `yeo-johnson` transformation for the very skewed `amount` column, keep `stratify: true` and a bigger test set (25%) so there are enough fraud cases to measure. Check the `pr` plot, which is more honest than ROC for rare classes.

Things to try:
```bash
dvc exp run -S preprocess.fix_imbalance_method=RandomUnderSampler
dvc exp run -S compare.sort_metric=Recall
dvc exp run -S compare.sort_metric=AUC -S preprocess.fix_imbalance=false
```

**Example 04: "What will this house sell for?"**
`task: regression`, `sort_metric: RMSE`. Linear models (lr, ridge, lasso) race tree models (rf, et, lightgbm).

The sample data hides a lesson: 1% of prices are deliberately wrong (4× too high). Because **RMSE punishes big errors heavily**, those few crazy prices dominate it, and a smooth linear model (Ridge) wins on RMSE. Look at the leaderboard, though: the **tree models have clearly lower MAE and MAPE**, so they are better on the normal 99% of houses. Switch the metric and see a different winner:

```bash
dvc exp run -S compare.sort_metric=MAE                 # tree model wins
dvc exp run -S preprocess.transform_target=true        # squash the extreme prices
dvc exp run -S "compare.models=[huber,rf,lightgbm]"    # huber = outlier-resistant linear
dvc exp show
```
Lesson: **the metric you pick decides the winner.** Choose it from the business question, not from habit.

**Example 05: Feature engineering for linear models**
Same house data, but `polynomial_features` creates area², area×bedrooms, city×area etc., so linear models can learn curves and interactions. `remove_multicollinearity` then drops near-duplicate columns from that explosion, and `transform_target` reshapes the skewed price column so the few crazy prices matter less. In our test run this cut the average error (MAE) from ~21 lakh (example 04) to ~14 lakh. Compare `dvc metrics show` for both to see it yourself.

**Example 06: Tiny multi-class data**
150 rows, 3 balanced classes. Accuracy is fine here. With so few rows, 10-fold CV gives a more reliable estimate, and simple models (knn, svm, lr) often win over big ensembles.

**Example 07: Stacking**
Top 3 models by AUC are combined by a meta-model. Compare with `-S ensemble.method=blend` and `-S ensemble.method=none` in one go:
```bash
dvc exp run -S ensemble.method=blend
dvc exp run -S ensemble.method=none
dvc exp show
```

**Example 08: Your own tuning grid**
Only `rf` is compared, then a full **grid search** over 36 combinations, including `class_weight: balanced` (a cheap alternative to SMOTE).

**Example 09: Try every model**
`models: null` + `budget_time: 5`. Use it once on new data, look at `reports/model_comparison.csv`, then put the top 3–5 into your real `params.yaml`.

### Example: switching to your own regression problem in 30 seconds

```yaml
base:
  task: regression
data:
  raw_path: data/raw/sales.csv
  target: monthly_sales
  stratify: false
  drop_columns: [store_id, row_id]
compare:
  models: [lr, ridge, rf, lightgbm]
  sort_metric: MAE
```
(keep the other blocks as they are)

---

## 8. Running experiments with DVC

`dvc exp run` runs the pipeline with **temporary** parameter changes, without editing `params.yaml`, and remembers each result.

```bash
# one change
dvc exp run -S preprocess.normalize_method=robust

# several changes in one experiment
dvc exp run -S preprocess.fix_imbalance=true -S tune.n_iter=50

# lists need quotes
dvc exp run -S "compare.models=[rf,lightgbm]"

# queue many, then run them all
dvc exp run --queue -S compare.sort_metric=F1
dvc exp run --queue -S compare.sort_metric=AUC
dvc exp run --queue -S compare.sort_metric=Recall
dvc exp run --run-all
```

**Compare all experiments in one table:**
```bash
dvc exp show
dvc exp show --only-changed          # hide columns that are the same everywhere
dvc exp show --sort-by reports/metrics.json:f1 --sort-order desc
```

**Keep the best one:**
```bash
dvc exp apply <experiment-name>      # copies its params + results into your folder
git add . && git commit -m "use robust scaling + SMOTE"
```

**Other useful commands:**
```bash
dvc params diff                      # what changed vs last commit
dvc metrics diff                     # did scores go up or down?
dvc exp remove <name>                # delete an experiment
dvc exp branch <name> my-branch      # turn an experiment into a git branch
dvc status                           # which stages are out of date
dvc repro --force                    # re-run everything even if nothing changed
```

**Back up data and models (optional):**
```bash
dvc remote add -d storage D:/dvc-storage   # any folder / drive / S3 / GDrive
dvc push                                   # upload data + models
dvc pull                                   # on another machine: download them
```

---

## 9. Using your own data

**Checklist before the first run:**

1. Save as **CSV** with a header row. Put it in `data/raw/`, e.g. `data/raw/loans.csv`.
2. Run `dvc add data/raw` again (it re-fingerprints the folder) and commit.
3. In `params.yaml` set:
   - `base.task`: classification or regression
   - `data.raw_path`: `data/raw/loans.csv`
   - `data.target`: exact column name
   - `data.drop_columns`: IDs, names, phone numbers, leaky columns
   - `compare.sort_metric`: a metric valid for your task (see 6.4)
4. First run with the **fast debug** settings (example 02) to catch errors quickly.
5. Then switch to full settings and use `dvc exp run` to try strategies.

**Data quality tips:**

| Problem in your data | What to do |
|---|---|
| ID / name / phone columns | Put in `drop_columns` |
| A column that's only known after the outcome | Put in `drop_columns` (**leakage**: gives unreal scores) |
| Target labels written differently (`Yes`, `yes`, `Y`) | Clean them in the CSV first |
| Numbers stored as text (`"1,200"`, `"₹500"`) | Clean in the CSV, or they'll be treated as categories |
| Numeric codes (pincode, store_id) | `preprocess.categorical_features: [pincode]` |
| Date columns | Leave them; PyCaret extracts day/month/year. Or list in `preprocess.date_features` |
| Very skewed numbers (income, amount) | `numeric_imputation: median`, `normalize_method: robust`, `transformation: true` |
| Minority class < 20% | `fix_imbalance: true`, `sort_metric: F1` or `AUC` |
| > 50 columns | `feature_selection: true` |
| > 100k rows | Start with `sample_rows: 20000`; then `fold: 3`, models `[lr, lightgbm, et]`, `tune.n_iter: 10` or `tune.time_limit` |
| < 1,000 rows | `fold: 10`, simpler models `[lr, knn, nb, rf]`, `test_size: 0.25` |

---

## 10. Predicting on new data

`models/model.pkl` contains **both** the preprocessing steps and the model, so you can give it raw data in the same format as the training CSV (the target column is not needed).

```bash
python src/predict.py --input data/new_customers.csv --output predictions.csv
```

The output CSV has all your columns plus:
- `prediction_label`: the predicted class or number (two-class: using the saved yes/no cut-off)
- `prediction_score`: (classification) confidence of the predicted class, 0–1

**Columns are checked first** against `models/schema.json`:
- a column the model was trained on is **missing** → stops with an error that names it
- a number column contains **text** (e.g. `"n/a"`) → stops with an error showing examples
- numbers stored as text are converted; **extra** columns are ignored (with a note); column order doesn't matter

**Then the values are compared with the training data** (drift check). The prediction still runs, but you get a `note:` line for:
- numbers **outside the training range** (e.g. prices in dollars when the model learned rupees)
- text values the model **never saw** (a new product category)
- a column that is suddenly **much emptier** than in training (+20 points)
- for 20+ rows, a typical (median) value outside the training's 1st-99th percentile

With fewer than 20 rows every unusual value is reported; with more, only when it affects at least 5% of the rows. The UI and API show these notes next to the predictions. The test set is checked the same way after training (`test_drift` in `summary.json`), which is useful with `split: time`.

**Why this prediction?** (`--explain-method auto|shap|swap`: with `uv sync --extra shap`, tree models such as random forest or LightGBM get **exact SHAP values**, with the encoded pieces added back up into your original columns; other models, or no `shap` installed, use the column-swap method below. On a random forest the two methods agreed on the strongest reason in at least 18 of 30 rows in our test.) Add `--explain` and every row gets `reason_1`, `reason_2`, `reason_3`, e.g. `tenure = 2 (+31 pts)`: the column, its value, and how much it moved the chance of the answer (in percentage points; for regression in the target's unit) compared with typical training rows.

```bash
python src/predict.py --input new.csv --output predictions.csv --explain      # first 2000 rows
python src/predict.py --input new.csv --explain 100                            # first 100 rows
```

How it works: each column's value is swapped for values from 30 typical training rows (`models/background.csv`) while the other columns stay the same, and the row is predicted again. The average change is that column's effect. It works for every model (also blends and stacks) and speaks in your original columns, not the encoded ones. It looks at one column at a time, so effects that only appear when two columns change together can be split or missed: a guide, not proof. Speed: about 0.1 s for 200 Titanic rows with a random forest. This was chosen over SHAP: no extra library (SHAP would need its own pinned version), and it works for any model.

In your own Python code:
```python
from pycaret.classification import load_model, predict_model   # or pycaret.regression
import pandas as pd

model = load_model("models/model")
new = pd.read_csv("new.csv")
print(predict_model(model, data=new)[["prediction_label", "prediction_score"]])
```
Note: plain `predict_model` uses the 50% cut-off. To use the saved one (and the column check), read `models/schema.json` and pass `probability_threshold=schema["threshold"]`, or use `predict_frame()` from `src/utils.py`. From the UI, **Download model (.zip)** gives you `model.pkl`, `schema.json`, `params.yaml` and a README with this code filled in.

---

## 11. Understanding the outputs

| File | What it is | How to read it |
|---|---|---|
| `reports/model_comparison.csv` | Leaderboard of all compared models (cross-validated on train data) | Sorted by your `sort_metric`. Also look at `TT (Sec)` = training time. If a fast model is within ~1% of the best, it may be the better choice. |
| `reports/best_model.json` | Name and parameters of the final model | See what tuning picked |
| `reports/metrics.json` | Scores on the held-out **test set** | The honest number to report |
| `reports/summary.json` → `test_ci` | 95% confidence range of each test score (bootstrap; `test_ci_method`: single rows, whole groups for a group split, whole series or blocks of time steps for forecasts) | Wide range = test set too small to tell close runs apart. If two runs' ranges overlap a lot, they may not really differ. |
| `reports/summary.json` → `data_checks` | Split notes + leakage check per column | Any `suspicious_columns`? Fix those before trusting any score. |
| `reports/summary.json` → `threshold` | The yes/no cut-off search | Cut-off used, score at 50% vs at the chosen cut-off |
| `models/schema.json` | Columns, types and cut-off the model expects | Used by `predict.py` and the API |
| `reports/plots/*.png` | Charts | See 6.8 |
| `models/model.pkl` | Preprocessing + model in one file | Use with `predict.py` |
| `dvc.lock` | Exact fingerprints of data, params, outputs for this run | Commit it, so anyone can reproduce your run |

**Why are leaderboard scores and test scores different?**
1. **Leaderboard = average over CV folds on training data**; test = one fresh set. Some difference (±2–3%) is normal.
2. For two-class problems, Recall, Precision and F1 are always measured for the **positive class** (the alphabetically last label, e.g. `yes` or `1`), both in the leaderboard and in `metrics.json`, so the two are directly comparable. (PyCaret would otherwise average over both classes for text labels; `train.py` fixes this.)
3. A **big** gap (train CV much higher than test) means **overfitting** or **leakage**: check `drop_columns`, use simpler models, or more regularization.

**Is my score good?** Compare with the `dummy` model (add `dummy` to `compare.models`). Your model must clearly beat it. For example, 80% accuracy on churn data where 80% are "no" is **zero skill**.

---

## 12. Troubleshooting

| Error / problem | Fix |
|---|---|
| `pip install pycaret` fails, or `Failed to build pmdarima ... No module named 'numpy'` | You're on Python 3.12+ (no ready-made wheels). Use Python 3.11: `uv sync` (step 5.2) does this for you. |
| Mac: `OSError: dlopen(... lib_lightgbm.dylib) Library not loaded: @rpath/libomp.dylib` | `brew install libomp` (install Homebrew from brew.sh first if needed), then run again |
| Linux: `OSError: libgomp.so.1: cannot open shared object file` | `sudo apt install libgomp1` (Debian/Ubuntu), then run again |
| UI: page loads but nothing works / `Address already in use` | Another server is on that port: use `--port 8001` |
| UI: run stuck on "queued" | Another run is training (one at a time). Wait, or stop it. |
| `ERROR: failed to initiate DVC - '.dvc' exists` | Harmless: DVC is already set up in this folder. Skip `dvc init`. |
| `ImportError: cannot import name '_print_elapsed_time' from 'sklearn.utils'` | scikit-learn is too new for PyCaret. Install the pinned versions: `uv sync`, or `pip install -r requirements.txt` in a fresh venv. |
| `uv`: `Failed to build pmdarima` ... `No module named 'numpy'` | uv picked Python 3.12+. Run `uv python pin 3.11`, delete `.venv` and `uv.lock`, then `uv sync`. Check `requires-python = ">=3.10,<3.12"` in `pyproject.toml`. |
| `ModuleNotFoundError: six` | `pip install six` (already in requirements.txt) |
| `[CONFIG ERROR] data.target 'xyz' not found` | Target name doesn't match the CSV header. The error lists the real column names. |
| `[CONFIG ERROR] compare.sort_metric ... not valid` | You used a classification metric for regression or vice versa (see 6.4) |
| `ValueError: Estimator xgboost not available` | `pip install xgboost` (or catboost) |
| `output 'data/processed' is already tracked by SCM` | `git rm -r --cached data/processed` then `dvc repro` |
| `dvc repro` says "didn't change, skipping" | Nothing changed. Use `dvc repro --force` to re-run anyway. |
| You added/changed a CSV but DVC doesn't notice | Run `dvc add data/raw` again |
| `[CONFIG ERROR] polynomial_features and feature_selection / remove_outliers cannot both be true` | PyCaret bug; turn one off. Use `remove_multicollinearity` to trim polynomial columns and `transform_target` to soften extreme targets. |
| Tuning fails with `custom_grid` | The grid's parameter names don't match the winning model. Use one model in `compare.models` (example 08) or fix the names. |
| SMOTE error "Expected n_neighbors <= n_samples" | Minority class is too small (<6 rows in a fold). Use `RandomOverSampler` or fewer folds. |
| Very slow | `sample_rows: 20000` for a first look, fewer models, `fold: 3`, `tune.time_limit`, `plots: []`, avoid `knn/rbfsvm/gpc/mlp` on big data (a warning in the log names them above 50,000 training rows) |
| `removed free-text column(s) [...]` | A column of sentences was found. Set `free_text: use` to turn it into word counts, or ignore if it doesn't matter |
| `note: 'x': ... outside the range seen in training` when predicting | New data differs from training: check units, typos, or whether the source changed. The prediction ran, but treat those rows with care |
| LightGBM warnings like "No further splits with positive gain" | Harmless; ignore |
| `MemoryError` | `polynomial_features: false`, smaller `max_encoding_ohe`, `feature_selection: true` |
| `WARNING: 'x' alone predicts <target> with AUC 0.99` | Probably a leak: check the column is known *before* the outcome. If not, add it to `drop_columns` (or `leakage_check: drop`). If it's honest, raise `leakage_threshold`. |
| `predict.py`: `missing column(s) the model was trained on` | The new file must have every training column (the error lists them). The target column is not needed. |
| `data.split is 'group', so data.group_column is required` | Set `group_column` (or `time_column` for `split: time`). |
| `'when': 30 of 300 values (10%) could not be read as dates, e.g. [...]` | Some dates are typos or in a format pandas can't read. Fix or empty them in the file. If dates are written day first (31/12/2024), set `data.dayfirst: true`. |
| UI asks for an "access token" | Login is switched on (`api_token` or user accounts in `configuration.json`); ask whoever runs the server for your token. |
| Upload fails with "larger than the … MB limit" | Raise `max_upload_mb` in `configuration.json` and restart the server. |
| Upload fails with "no rows", "doesn't look like a CSV text file" or "need at least 2 columns" | The file is empty, only has a header, is an unsupported spreadsheet / zip file, or uses `;` or tabs between values | Save it from your spreadsheet as **CSV (comma-separated)** with a header row and data rows |

---

## 13. Cheat sheet: which option when?

```
What is my target?
├── category (yes/no, A/B/C) → task: classification
│     ├── classes balanced?      → sort_metric: Accuracy
│     ├── one class < 20%?       → sort_metric: F1 or AUC, fix_imbalance: true
│     ├── missing a positive is very bad? → sort_metric: Recall
│     └── false alarms are very bad?      → sort_metric: Prec.
└── number (price, sales)  → task: regression
      ├── explain in units ("₹2L off")  → MAE
      ├── big errors are very bad        → RMSE
      ├── huge range (1k to 1cr)         → RMSLE, or transform_target: true
      └── business % reporting           → MAPE
```

| Situation | Settings |
|---|---|
| First run on new data | Example 02 (fast debug) |
| "Which model family?" | Example 09 (`models: null`) |
| Missing values + outliers | `numeric_imputation: median`, `normalize_method: robust` |
| Skewed numeric columns + linear models | `transformation: true` |
| Data has typos/errors in target | `remove_outliers: true`, `outliers_threshold: 0.01` |
| Many columns | `feature_selection: true`, `remove_multicollinearity: true` |
| Linear model needs to learn curves | `polynomial_features: true` + `remove_multicollinearity: true` |
| Many text/category columns | `models: [..., catboost]`, tune `max_encoding_ohe` |
| Need explainable model | `models: [lr, dt]`, `ensemble.method: none` |
| Need maximum accuracy | `models: [rf, lightgbm, xgboost, catboost]`, `tune.n_iter: 50`, `search_library: optuna`, `ensemble.method: stack` |
| Training is too slow | `fold: 3`, fewer models, `tune.enabled: false` |
| Results look "too good" | Check for leakage → `drop_columns` |

**General workflow that works:**
1. Fast debug run → pipeline works
2. Try all models → shortlist 3–5
3. Choose the right `sort_metric` for your business goal
4. Experiment with preprocessing (`dvc exp run -S ...`), one idea at a time
5. Tune the best (`n_iter: 50`), optionally ensemble
6. Check test score vs `dummy`, check plots
7. `dvc exp apply` best → `git commit` → done

---

## 14. Web UI and REST API

The same pipeline, without touching YAML or the terminal. Every run uses the **same scripts** as `dvc repro` (`src/ingest.py`, `src/train.py`, `src/evaluate.py`), so results are identical.

### 14.1 Start the server

```bash
uv run python -m app.serve          # or ./run.sh; settings from configuration.json
```

| Open | What |
|---|---|
| http://localhost:8000 | The web UI |
| http://localhost:8000/docs | Interactive API docs (try every endpoint in the browser) |

Leave the terminal open while you use it. `Ctrl+C` stops the server.

Options (`configuration.json`, see 14.8 for every key):

| Key | Default | Meaning |
|---|---|---|
| `storage_dir` (configuration.json) | `storage` | Where uploads and runs are saved |
| `max_jobs` (configuration.json) | `1` | How many trainings run at the same time. Others wait in a queue. Training uses all CPU cores, so 1 is usually best. |

By default only **this computer** can open it (`127.0.0.1`). To let others on your network use it, first switch login on (section 14.8: `python scripts/users.py add NAME --role admin`), then start it with `uv run python -m app.serve --host 0.0.0.0` (or set `host` in `configuration.json`). Without login the server refuses to start on a network address, and refuses requests from other computers, unless you add `--insecure` (`insecure_network: true`); then it prints a warning and every page shows a red "Not protected" banner. Never expose it to the internet without login and HTTPS.

### 14.2 Using the UI

- **Help** (top bar) opens the beginner's guide ([`docs/HELP.md`](HELP.md)).
0. **Step by step or all options.** New runs open in **Step by step** mode: 1 what to predict (target, problem type, ignored columns, data report, "what matters most?"), 2 how long you can wait (quick / balanced / best), 3 the few checks that decide whether the score is honest (split by group or time, fairness columns, quick look; for forecasts the date / series / horizon / covariates / models), 4 review and start. **All options** shows the full form; the choice is remembered in the browser.
1. **Your data**: drag a CSV in (or pick one uploaded earlier). You see rows, columns, gaps, and a table of every column with examples.
2. **What do you want to predict?** Pick the target column. The UI:
   - suggests **classification** or **regression** from that column (with examples of each), and lets you change it
   - pre-ticks ID-like columns to ignore: named like an ID (`*_id`, `email`, `phone` …) or text that differs in every row; unique whole numbers are kept (click a column to toggle)
   - warns when one answer is rare and suggests the right score
   - offers a third problem type, **Forecast**, when you want future values of a series (section 6.9)
   - warns in the side panel **before** training when slow models (KNN, RBF-SVM, Gaussian Process, MLP) or class balancing are chosen on more than 50,000 rows, and suggests a quick look
   - shows a **data report**: duplicate rows, constant or mostly empty columns, extreme values, pairs of columns that move together, and a bar chart of the answers (`/checks` endpoint)
   - asks **What matters most?** in plain words, which sets the winner-picking score and the yes/no cut-off goal together. Two answers: *balanced* (F1), *catch as many real cases as possible* (AUC + F2 cut-off), *avoid false alarms* (AUC + F0.5 cut-off), *be right as often as possible* (Accuracy). More answers: balanced (F1) or accuracy. Numbers: *small mistakes on average* (MAE), *avoid big misses* (RMSE), *small mistakes in percent* (MAPE). You can still change both settings individually.
3. **Quick settings**: *Quick test*, *Balanced (recommended)* or *Best accuracy*. These fill in the options below, and you can still change any of them.
4. **Options**: every `params.yaml` option, each with an explanation, plus an explanation of the selected choice. Models come as cards with a speed tag (fast / medium / slow). Score types explain when to use each. Tick **Show advanced options** for outliers, feature tricks, custom tuning grids and any extra PyCaret setting (JSON).
5. **Side panel**: summary of what will happen, live error checking, and the exact settings as **YAML** (paste into `params.yaml` to run with DVC), **JSON**, or a ready **API call** (curl). You can also **import** an existing params.yaml.
6. **Start training** opens the run page:
   - progress bar + 7 steps (Load data → Clean → Compare models → Fine-tune → Team-up → Final model & charts → Final exam)
   - a **live model race** table that fills in as each model finishes
   - technical log (live)
   - **Stop** button
   - tick **Hide the exam score until I pick my final run** before starting when you plan to try several variants. The run then shows only its training (CV) score. Compare runs by that score, then press **This is my final run: show the exam score** on the one you choose. Choosing between many runs by their exam score quietly turns the exam into training data and makes the reported score too optimistic. When more than 3 runs on the same file show their exam score, the results page reminds you. While locked, nothing computed from the exam rows is visible through any page or API route (log, results, charts, compare, downloads); the exam details appear under **Exam details** (`GET /api/jobs/{id}/exam-log`) after unlocking.
7. **Results** (when finished):
   - a plain-English verdict ("right 81% of the time, catches 27% of real 'yes' cases…") plus warnings when something looks weak
   - score cards, each translated into a sentence
   - winning model, cleaning steps, how the score changed after tuning / team-up
   - charts with an explanation of how to read each one (click to enlarge)
   - examples from the final exam (actual vs predicted, ✅ / ❌)
   - **Fairness: exam scores per group** for each `sensitive_columns` column, with warnings
   - **Use the model on new data**: upload a CSV and get predictions + download; tick **Explain each prediction** for the top 3 reasons per row
   - download the model as a **.zip** (model + `schema.json` with the cut-off + `params.yaml` + how-to), the bare `.pkl`, and the `params.yaml` used
   - **Run again with changes** reloads the same settings into the form
8. The **Runs** sidebar lists every run with status and its **CV (training) score** (🔒 = exam hidden). **Compare runs** sorts runs best CV score first and marks the best.

### 14.3 API reference

All endpoints are under `/api`. Full schemas and a "Try it out" button are at `/docs`.

For Excel uploads, the optional `sheet` query parameter selects an existing worksheet by its name (URL-encode spaces and other special characters). If omitted, the first worksheet is used. `sheet` is only accepted for `.xlsx` files. The upload size limit applies to the original file, and compressed Excel contents are checked before reading.

| Method | Endpoint | What it does |
|---|---|---|
| `POST` | `/api/datasets` | Upload a CSV or Excel `.xlsx` (form field `file`, max `max_upload_mb`; optional `?sheet=WorksheetName` for Excel). Returns `dataset_id`, `path`, rows, column profile, `suggested_target`, preview, and Excel `sheet` and `sheets` metadata. |
| `GET` | `/api/datasets/{dataset_id}/checks?target=&task=` | Leakage check before training (each column's stand-alone score, the `suspicious` list) and the data report (`quality`: duplicates, constant / mostly empty columns, outliers, correlated pairs, target balance, plain-English `notes`) |
| `GET` | `/api/datasets` | List uploaded datasets |
| `GET` | `/api/datasets/{dataset_id}` | Column profile + preview |
| `DELETE` | `/api/datasets/{dataset_id}` | Delete an upload |
| `GET` | `/api/options` | Every option with help text, choices per task, presets |
| `GET` | `/api/params/default` | The repo's `params.yaml` as JSON |
| `POST` | `/api/params/validate` | Check params without training (same body as `/api/train`) |
| `POST` | `/api/params/to-yaml` | JSON dict → YAML text |
| `POST` | `/api/params/from-yaml` | YAML text → JSON dict |
| `POST` | `/api/train` | **Start training in the background.** Returns `job_id` immediately (HTTP 202). `"lock_test": true` hides the exam scores until unlocked. |
| `POST` | `/api/jobs/{job_id}/unlock-test` | Show the exam scores of a locked run (do it once, for the run you chose) |
| `POST` | `/api/jobs/{job_id}/reproduce` | Run it again with the same data and settings; the new run's results include `reproduction` (same data / code / versions, scores match) |
| `GET` | `/api/me` | Who is logged in (name, role) and whether login is on |
| `GET` | `/api/registry` | Models in use: name, version in use, history, number of predictions |
| `POST` | `/api/registry/{name}/promote` | Put a completed run in use under `name` (`{"job_id", "note"}`); the previous version is archived. The first person to use a name owns it; after that only the owner or an admin may promote |
| `POST` | `/api/registry/{name}/retire` | Stop using `name` (its owner or an admin) |
| `POST` / `DELETE` | `/api/registry/{name}/feedback-key` | Create (shown once) or revoke the key an app sends as `X-Feedback-Key` with outcomes (owner or admin) |
| `POST` | `/api/models/{name}/predict-rows` | Predict with the model in use; every row gets a `prediction_id` |
| `POST` | `/api/models/{name}/feedback` | `{"outcomes": [{"prediction_id", "actual"}]}`: what really happened. Only from the owner, an admin, or with the name's `X-Feedback-Key` |
| `GET` | `/api/models/{name}/monitor?days=30` | Per day: volume, confidence, drift share, real-life scores; vs the exam; warnings |
| `GET` | `/api/jobs` | All runs, newest first |
| `GET` | `/api/jobs/{job_id}` | Status, `progress` (0–100), `stage`, `message`, live leaderboard, and results when done |
| `GET` | `/api/jobs/{job_id}/logs?offset=N` | Log text from byte `N`; header `X-Next-Offset` tells you where to continue |
| `GET` | `/api/jobs/{job_id}/results` | Test scores, leaderboard, summary, best model, plot URLs, sample predictions; `cv_score`, `test_locked`, `exam_views` (runs on this file that show their exam score). Locked runs return no test scores, ranges, examples or fairness. |
| `GET` | `/api/jobs/{job_id}/params` | The exact params.yaml used |
| `GET` | `/api/jobs/{job_id}/plots/{file}` | A chart (PNG) |
| `GET` | `/api/jobs/{job_id}/model` | Download `model.pkl` (predicts at 50% on its own) |
| `GET` | `/api/jobs/{job_id}/bundle` | Download a `.zip`: `model.pkl`, `schema.json` (columns, normal values, cut-off), `params.yaml`, `README.txt` with code that applies the cut-off |
| `POST` | `/api/jobs/{job_id}/predict` | Upload a CSV or Excel `.xlsx` (`file`, optional `?sheet=WorksheetName` for Excel), get predictions as JSON (`?format=csv` for a file). Columns are checked first; `notes` lists column and drift warnings. `?explain=true` adds `reason_1..3` (first 2000 rows). |
| `POST` | `/api/jobs/{job_id}/predict-rows` | **Real-time:** `{"rows": [{col: value, ...}]}` → predictions as JSON. The model stays loaded after the first call (milliseconds after that). `"explain": true` adds `reason_1..3` and structured `reasons` (`effect` = change in the chance, or in the predicted value); up to 500 rows. |
| `GET` | `/api/jobs/{job_id}/schema` | Columns, types and yes/no cut-off the model expects |
| `GET` | `/api/compare?ids=a,b` | Side-by-side runs: CV + test scores with confidence ranges, cut-off, leakage flags, every setting that differs |
| `POST` | `/api/storage/cleanup?days=30&dry_run=true` | List (or with `dry_run=false`, delete) finished runs and unused datasets older than N days |
| `POST` | `/api/auth` | Check an access token (`{"token": "..."}`) |
| `GET` | `/api/health` | Server up? Also says whether a token is required and the upload limit |
| `POST` | `/api/jobs/{job_id}/cancel` | Stop a queued/running job |
| `DELETE` | `/api/jobs/{job_id}` | Delete a finished run |

**Job status values:** `queued` → `running` → `completed` / `failed` / `cancelled`. A failed job has `error` (one line) and `error_detail` (the last log lines).

### 14.4 The `/api/train` body

```json
{
  "dataset_id": "ds_20261207_170902_ee1ae1",
  "name": "churn - balanced",
  "merge_defaults": true,
  "params": { "...same structure as params.yaml..." }
}
```

| Field | Meaning |
|---|---|
| `dataset_id` | From the upload (yours, or any if you are an admin or viewer). Sets `data.raw_path` for you. Without it, `params.data.raw_path` must point to a file inside one of the server's `data_dirs` (`configuration.json`, default `data/`). |
| `params` | **Same structure as params.yaml**, as JSON. Can be partial. |
| `params_yaml` | Alternative to `params`: send the YAML text itself (e.g. the contents of a params.yaml). |
| `merge_defaults` | `true` (default): missing keys are filled from the repo's `params.yaml`. `false`: only what you send is used (the UI does this). |
| `name` | Optional label shown in the UI. |

Invalid settings are rejected **before** training, with HTTP 422 and a list of plain-language errors:
```json
{"detail": {"message": "invalid params",
            "errors": ["compare.sort_metric 'F1' is not valid for regression. Use one of: ['MAE', 'MAPE', 'MSE', 'R2', 'RMSE', 'RMSLE']"]}}
```

### 14.5 Examples

**curl: upload → train → poll → results**
```bash
# 1. upload
curl -F file=@data/raw/house.csv http://localhost:8000/api/datasets
#   → {"dataset_id": "ds_...", "path": ".../storage/datasets/ds_.../data.csv", "rows": 2500, "columns": [...]}

# 2. train (JSON params)
curl -X POST http://localhost:8000/api/train -H "Content-Type: application/json" -d '{
  "dataset_id": "ds_...",
  "params": {
    "base": {"task": "regression"},
    "data": {"target": "price_lakh", "drop_columns": ["house_id"], "stratify": false},
    "compare": {"models": ["lr", "rf", "lightgbm"], "sort_metric": "MAE"},
    "tune": {"enabled": true, "n_iter": 20},
    "reports": {"plots": ["error", "feature"]}
  }}'
#   → {"job_id": "job_...", "status": "queued", "status_url": "/api/jobs/job_...", ...}

# 3. progress
curl http://localhost:8000/api/jobs/job_...
#   → {"status": "running", "progress": 42, "message": "Training Random Forest Regressor (2/3)", ...}

# 4. results
curl http://localhost:8000/api/jobs/job_.../results
```

**Send an existing params.yaml as-is**
```bash
python - <<'PY'
import json, urllib.request
body = {"dataset_id": "ds_...", "params_yaml": open("examples/03_fraud_imbalanced.yaml").read()}
req = urllib.request.Request("http://localhost:8000/api/train", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
print(urllib.request.urlopen(req).read().decode())
PY
```
(The `dataset_id` replaces the `raw_path` inside the YAML.)

**Python client: the full flow**
```python
import time, requests   # pip install requests

API = "http://localhost:8000/api"

ds = requests.post(f"{API}/datasets", files={"file": open("data/raw/churn.csv", "rb")}).json()
print("uploaded", ds["dataset_id"], ds["rows"], "rows")

job = requests.post(f"{API}/train", json={
    "dataset_id": ds["dataset_id"],
    "name": "churn with SMOTE",
    "params": {
        "base": {"task": "classification"},
        "data": {"target": "churn", "drop_columns": ["customer_id"]},
        "preprocess": {"fix_imbalance": True},
        "compare": {"models": ["lr", "rf", "lightgbm"], "sort_metric": "F1"},
    },
}).json()

while True:
    j = requests.get(f"{API}/jobs/{job['job_id']}").json()
    print(f"{j['progress']:3d}%  {j['message']}")
    if j["status"] not in ("queued", "running"):
        break
    time.sleep(2)

res = requests.get(f"{API}/jobs/{job['job_id']}/results").json()
print("test scores:", res["test_scores"])
print("winner:", res["summary"]["winner"]["name"])

preds = requests.post(f"{API}/jobs/{job['job_id']}/predict",
                      files={"file": open("new_customers.csv", "rb")}).json()
print(preds["predictions"][:3])
```

**Check settings without training**
```bash
curl -X POST http://localhost:8000/api/params/validate -H "Content-Type: application/json" \
  -d '{"dataset_id": "ds_...", "params": {"base": {"task": "regression"}, "data": {"target": "price_lakh"}, "compare": {"sort_metric": "F1"}}}'
```

### 14.6 Where things are saved

```
storage/
├── datasets/ds_<date>_<id>/
│   ├── data.csv          ← your upload
│   └── meta.json         ← column profile
└── runs/job_<date>_<id>/
    ├── job.json          ← status, progress, timings
    ├── params.yaml       ← exact settings used
    ├── log.txt           ← full log
    ├── data/processed/   ← train/test split
    ├── models/model.pkl  ← the trained model
    ├── reports/          ← metrics.json, model_comparison.csv, summary.json, plots/ ...
    └── predictions/      ← files from /predict
```

Every run has its own folder, so runs never overwrite each other or your DVC workspace. `storage/` is ignored by Git and DVC. To promote a UI run into your DVC project, download its `params.yaml`, put it in the repo, and run `dvc repro`.

### 14.7 Notes

- Runs that were in progress when the server stopped are marked **failed** on the next start. Just run them again.
- **Compare runs** (top bar) shows two or more finished runs side by side. Judge them by CV score first; the test score is the final check, not something to keep optimizing.

### 14.8 Server settings, users and security

All server settings live in **one file**, `configuration.json` in the project folder (copy `configuration.example.json`; or point `AUTOML_CONFIG` at another file). Every key is optional. An environment variable `AUTOML_<KEY>` (e.g. `AUTOML_MAX_JOBS=2`) overrides the file, which is handy for Docker. Relative paths in the file are relative to the file's folder. A wrong key or value stops the server with a message saying which one. The ML settings stay in `params.yaml`.

| Key (env variable) | Default | What it does |
|---|---|---|
| `host` (`AUTOML_HOST`) | `127.0.0.1` | Where the server listens. `127.0.0.1` = only this computer. |
| `port` (`AUTOML_PORT`) | `8000` | Port of the main server and UI |
| `model_server_port` (`AUTOML_MODEL_SERVER_PORT`) | `8001` | Port of the prediction-only server |
| `workers` (`AUTOML_WORKERS`) | `1` | Server processes (several share one job queue) |
| `insecure_network` (`AUTOML_INSECURE_NETWORK`) | `false` | Allow a network address **without login** (see "Network safety" below) |
| `storage_dir` (`AUTOML_STORAGE`) | `storage` | Uploads, runs, job database, users file |
| `data_dirs` (`AUTOML_DATA_DIRS`, comma-separated) | `["data"]` | Folders that settings may read data files from, besides uploads |
| `allow_any_path_for_admins` (`AUTOML_ALLOW_ANY_PATH_FOR_ADMINS`) | `false` | Let admins read data files outside `data_dirs` |
| `users_file` (`AUTOML_USERS_FILE`) | `<storage_dir>/users.json` | User accounts (see below). As soon as one user exists, every `/api` call needs a token. |
| `api_token` (`AUTOML_API_TOKEN`) | not set (open) | One shared token; counts as an admin. Prefer user accounts (below). |
| `cors_origins` (`AUTOML_CORS_ORIGINS`, comma-separated) | `[]` | Other websites allowed to call the API from a browser. The built-in UI doesn't need it. |
| `max_upload_mb` (`AUTOML_MAX_UPLOAD_MB`) | `200` | Largest CSV accepted (uploads and prediction files). Uploads are streamed to disk. |
| `max_jobs` (`AUTOML_MAX_JOBS`) | `1` | Trainings that may run at the same time |
| `keep_days` (`AUTOML_KEEP_DAYS`) | not set (keep all) | At startup, delete finished runs and unused datasets older than this |
| `model_cache_size` (`AUTOML_MODEL_CACHE_SIZE`) | `5` | Loaded models kept in memory per server process |
| `model_cache_dir` (`AUTOML_MODEL_CACHE_DIR`) | Hugging Face's own | Where forecast model weights are downloaded |
| `mlflow_uri` (`AUTOML_MLFLOW_URI`) | not set | Log every run to MLflow, e.g. `sqlite:///mlflow.db` (needs `uv sync --extra tracking`) |
| `params_file` (`AUTOML_PARAMS_FILE`) | `params.yaml` | The default ML settings the UI and API start from |

```bash
cp configuration.example.json configuration.json     # then edit it
curl -H "X-API-Key: change-me" http://server:8000/api/jobs
python scripts/cleanup_storage.py --days 30 --dry-run    # cleanup by hand
```

**Users and roles.** Create accounts with the script; each person gets their own token (shown once, stored only as a SHA-256 hash):

```bash
python scripts/users.py add asha --role editor
python scripts/users.py add boss --role admin
python scripts/users.py list
python scripts/users.py remove asha
```

| Role | Can |
|---|---|
| `admin` | everything, everyone's data, storage cleanup |
| `editor` | upload, train, predict, put models in use; sees and changes **only their own** datasets and runs |
| `viewer` | read every run and predict; can't upload, train, delete or change anything |

Other people's items answer 404, so their ids aren't revealed. **File paths in settings** (`data.raw_path`, `data.joins[].path`) are only accepted inside an uploaded dataset you may see, or inside the folders listed in `data_dirs` (after following `../` and symbolic links); anything else is refused without reading it. Admins may read other files only when `allow_any_path_for_admins` is `true`. The command line (`dvc repro`) is not restricted: it reads whatever your `params.yaml` names. The top bar shows who is logged in. Use HTTPS (a reverse proxy) when tokens cross a network you don't trust. After you type your token, the server keeps it in a cookie that page scripts can't read (`HttpOnly`), that other sites can't send (`SameSite=Strict`), and that only travels over HTTPS when the page is served over HTTPS. Programs send the `X-API-Key` header instead. **Changes (POST, DELETE) from other web sites are refused**: a request whose `Origin` (or `Referer`) is not this server or one of `cors_origins` gets a 403, also with login off, so a web page you visit can't make your browser delete or train anything here. Programs such as curl send no `Origin` and are not affected. There is no single sign-on and no self-service password reset: an admin re-runs `users.py add` to issue a new token.

**Updating the server.** Code in `app/` is read when the server starts: after an update, restart it (or run with `--reload` while developing). The page adds a version number to its scripts, so a normal refresh then gets the new UI. Code in `src/` (the pipeline) is read fresh by every run, so it needs no restart. Restarting **during** a run is safe: each stage runs as its own process, writing to the run's `log.txt` and its exit code to a file, so it keeps running while the server restarts. The new server finds it and follows it again ("adopts" it); nothing is redone. This also covers `--reload` reloading the server when code changes.

**Jobs survive restarts.** Job state lives in SQLite (`storage/automl.db`). Several uvicorn workers (`--workers 4`) or servers on the same disk share one queue, and `max_jobs` counts across all of them. If a server stops while training, the next one picks the job up within ~30 s: if the stage process is **still running** it is adopted (it continues where it is); if it died too (machine reboot), the job **continues from the first unfinished stage**. After 3 interrupted tries the job is marked failed.

### 14.9 Models in use and monitoring

Put a finished run in use under a stable name (results page → **⭐ Put in use**, or the API). Apps then call the name; the run behind it can change without the apps noticing:

```bash
curl -X POST localhost:8000/api/registry/churn/promote -H "Content-Type: application/json" -d '{"job_id": "job_...", "note": "March data"}'
curl -X POST localhost:8000/api/models/churn/predict-rows -H "Content-Type: application/json" -d '{"rows": [{"tenure": 2, "monthly": 95, "contract": "month"}]}'
# -> each prediction has a prediction_id. Later, send what really happened (as the owner, or with the feedback key):
curl -X POST localhost:8000/api/registry/churn/feedback-key      # once: {"feedback_key": "fb_..."}, shown only now
curl -X POST localhost:8000/api/models/churn/feedback -H "Content-Type: application/json" -H "X-Feedback-Key: fb_..." -d '{"outcomes": [{"prediction_id": "...", "actual": "yes"}]}'
curl localhost:8000/api/models/churn/monitor        # per day: volume, confidence, drift share, real-life scores vs the exam
```

The **Models in use** page shows each name, the version in use, live quality next to the exam score, daily numbers and the history, with **Use this again** for a roll-back and **Stop using**. Warnings appear when real-life quality is clearly worse than the exam (at least 30 outcomes), when more than 20% of predicted rows had values the model never saw in training (each row is flagged on its own), or when no outcomes have come back yet. A run that is in use can't be deleted, and a run with a hidden exam score must be revealed before it can be put in use.

**Who may change a name.** A name belongs to the person who first put it in use (shown as *Owner*). Only the owner or an admin can put a new version in use under it, roll back, stop it, or send real outcomes; everyone else gets a clear refusal, so nobody can replace your model or feed it fake outcomes. An app that sends outcomes for you uses the name's **feedback key** (Models in use page → *Create key*), which you can replace or revoke at any time.

### 14.10 Separate model server (heavy traffic)

```bash
uv run python -m app.serve --model-server --workers 4    # port: model_server_port (8001)
curl -X POST localhost:8001/predict/churn -H "X-API-Key: $TOKEN" -H "Content-Type: application/json" -d '{"rows": [...]}'
```

It only predicts with models in use, from the same `storage/` and with the same tokens, and logs to the same place, so feedback and monitoring work across both. Each worker process keeps up to 5 models loaded (`model_cache_size`), with one lock per model; a model is loaded once per worker, one load at a time. Four workers answer four requests at once. Unexpected errors are answered in plain words and written with their details to `storage/logs/model_server.log` (main server: `storage/logs/server.log`).

### 14.11 Reproducing a run, and MLflow

Every run (CLI or UI) writes `reports/manifest.json`: SHA-256 of the data file, settings, code and library versions. **⟲ Reproduce** on the results page (`POST /api/jobs/{id}/reproduce`) runs it again with the same data and settings. The new run reports whether data, code and versions are the same and whether the **scores match exactly** (they do, thanks to the fixed `random_state`). With `AUTOML_MLFLOW_URI` set, every run also logs its settings, test scores and files to MLflow (one experiment per target). MLflow 3 needs a database store such as `sqlite:///mlflow.db`, not a plain folder.

---

## 15. Tests

```bash
uv sync                                   # installs pytest (dev group)
uv run pytest -m "not slow"               # ~1 s: split, leakage, cut-off, column + drift check, sampling, free text, config, API
uv run pytest                             # + end-to-end training, forecasting, serving, UI (~3 min)
uv run playwright install chromium        # once, for the browser tests (-m ui)
AUTOML_BENCH_DIR=~/kaggle uv run pytest -m bench   # score floors on Titanic / Telco / credit card
```

For the benchmark, put `titanic.csv`, `telco.csv` and `creditcard.csv` in one folder (see `tests/test_benchmarks.py` for links). Run all tests after every change. If a score falls below its floor, the change made the model worse.
- One run at a time by default; the rest wait as **queued**.
- **Stop** ends the training process and its worker processes immediately.
