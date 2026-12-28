# Candor

**AutoML that tells you the truth about your model.**

[![CI](https://github.com/sahilsnghai/candor-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/sahilsnghai/candor-ml/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)

Upload a table, pick the column to predict, and Candor builds, tests and explains a model for you, in plain
English, on your own computer. It does classification (yes/no, categories), regression (numbers) and, with an
optional extra, forecasting over time. Most importantly, it **tells you when a model isn't good enough**, instead
of handing you a number and leaving you to guess whether to trust it.

![Candor's results page for a sales forecast: exam score in plain words, data notes and score cards](docs/assets/sales-run.png)

---

## Why Candor?

Most AutoML tools are built to get you the highest score. Candor is built to get you an **honest** one:

- **The exam stays locked.** The test rows (the "exam") are never used to choose anything: not the model, the
  yes/no cut-off, the columns or the fill values. A test checks this end to end. You can also hide the exam score
  until you pick your final run, so trying many variants can't fool you.
- **It checks for real skill.** Every model is compared with one that just guesses the most common answer. If it
  doesn't clearly beat guessing, you get a red **No real skill** warning.
- **It doesn't over-tune the cut-off.** The yes/no cut-off only moves away from 50% when a careful check on rows
  it didn't choose from says the gain is real.
- **It warns you in plain words:** columns that give the answer away (leaks), new data that looks different from
  the training data (drift), exams too small to trust, likely score ranges, and fairness gaps between groups.
- **Your data stays on your computer.** Nothing is uploaded. Only the pretrained forecasting models are downloaded,
  once; after that, runs make no network calls.
- **Every run can be repeated.** The web UI, the API and the command line run the same scripts and give identical
  results (tested), and every run records its data, settings and versions.

## Why I built this

I'm a software engineer, not a data scientist. Over the years I've tried many times to really learn machine learning: the courses, the books, the notebooks. Every time, it sort of made sense while I was doing it. Then a few months later most of it was gone. My day job doesn't involve ML, so I never got the regular hands-on practice that makes things stick.

So I built the tool I wished I'd had. If you understand the basic ideas (what a train/test split is, why overfitting is bad, roughly what a model does), you can use this to build real models, see what each step actually does, and learn as you go. It explains its choices in plain English and tells you honestly when a model isn't good enough, instead of handing you a number and leaving you to figure out whether to trust it.

I know this might look like a step backwards. Everyone's talking about AI taking our jobs, and here I am building a tool that walks you through model building one step at a time. But that's the point. This is for people who still want to understand how it works: how a model actually gets built, what happens at each stage, and what the whole ML process looks like from above.

---

## Quick start (5 minutes)

### With uv

Needs [uv](https://docs.astral.sh/uv/getting-started/installation/) (it installs Python 3.11 for you). On a Mac, also
run `brew install libomp` once (LightGBM needs it; get Homebrew from [brew.sh](https://brew.sh)).

```bash
git clone https://github.com/sahilsnghai/candor-ml.git
cd candor-ml
uv sync                                     # installs everything (3-5 minutes the first time)
uv run python scripts/make_sample_data.py   # practice files in data/raw/ (churn, fraud, house prices, flowers)
uv run python -m app.serve                  # then open http://127.0.0.1:8000
```

Upload `data/raw/churn.csv`, pick `churn` as the column to predict, and follow the steps. Every option has a
plain-English explanation, and **Help** in the top bar is a full beginner's guide.

Prefer the command line? One settings file, one command:

```bash
uv run dvc init -q        # once
uv run dvc repro          # trains with params.yaml; scores in reports/metrics.json
```

### With Docker

```bash
git clone https://github.com/sahilsnghai/candor-ml.git
cd candor-ml
docker compose up --build                   # then open http://127.0.0.1:8000
```

Your runs are kept in the Docker volume `candor-storage`. Only this computer can open it. For forecasting, build with
`EXTRAS=timeseries docker compose up --build`.

### Forecasting (optional)

```bash
uv sync --extra timeseries                  # AutoGluon + pretrained models (about 1 GB)
uv run python scripts/download_models.py    # optional: download the pretrained models now, not on first use
```

---

## What it does

| | |
|---|---|
| **Problems** | Yes/no and multi-answer classification, regression, time-series forecasting (many series, covariates) |
| **Models** | Races up to 25 PyCaret models with cross-validation, tunes the best, optionally combines the top ones. Forecasts: 30 models incl. zero-shot Chronos, Toto and TimesFM |
| **Data checks** | Leak check on the training rows, free-text detection, mixed date formats, time and group splits that never mix train and test |
| **Results** | Exam scores with likely ranges, a no-skill check, the yes/no cut-off chosen honestly, fairness per group, reasons per prediction |
| **Use the model** | Predict a CSV or single rows, with column checks and drift warnings; download a `.zip` with working code |
| **Models in use** | Give a model a stable name, roll back, send real outcomes back and watch live quality |
| **Join files** | Add columns from other files (holidays, store details) by matching columns, also when predicting |
| **Run anywhere** | Web UI, REST API (docs at `/docs`), command line with DVC, Docker; optional login with roles |

---

## Screenshots

**Start a run:** drop in a CSV; past runs are listed on the left with their status and score.

![New training run page with the CSV drop area and the list of past runs](docs/assets/home.png)

**Model race:** every model that competed, scored with cross-validation on the training rows, best first.
Below it, upload new rows to get a prediction for each one.

![Model race table ranking models by F1, with the predict-on-new-data panel above it](docs/assets/multi-model-run.png)

**Charts and exam examples:** each chart says in one line how to read it, followed by real test rows next to what
the model said.

![ROC curve, confusion matrix and feature importance charts, followed by example rows from the final exam](docs/assets/charts.png)

---

## How it compares

Candor stands on the shoulders of great open-source libraries, and uses two of them inside.

| | **Candor** | **PyCaret** | **AutoGluon** | **MLJAR AutoML** |
|---|---|---|---|---|
| Made for | People who don't write code, and learners | Python users (low-code) | Python users who want top accuracy | Python users who want automatic reports |
| How you use it | Web UI, REST API or one YAML file | Python | Python | Python |
| Accuracy | Same models underneath (PyCaret, AutoGluon): **not more accurate** | Good | Usually the best (multi-layer stacking) | Strong |
| Honesty checks | **On by default:** exam lock, no-skill check, careful cut-off, leak and drift checks, small-exam warnings | Tools available; you choose and wire them | Tools available; you choose and wire them | Explanations and reports; you judge the rest |
| Forecasting | Yes, via AutoGluon (optional extra) | Yes | Yes | Not its focus |
| Maturity | New, one maintainer | Mature, large community | Mature, backed by Amazon | Mature |
| License | Apache-2.0 | MIT | Apache-2.0 | MIT |

**Use PyCaret or AutoGluon directly** if you write Python and want full control or the last bit of accuracy.
**Use Candor** if you want a guided, honest first model without writing code, or want to see how model building
works step by step.

---

## Limitations

Candor is a quick, honest first model for **one clean table**, on **one computer**. It doesn't prepare your data,
the leak and drift checks look at one column at a time, reasons per prediction are approximate, and it's pinned to
PyCaret 3.3 (Python 3.11). **TimesFM 3 is for non-commercial use only** (Google's license), so Candor never picks
it for you. All known limits, with what they mean for you and what to do: **[docs/LIMITATIONS.md](docs/LIMITATIONS.md)**.

---

## Documentation

| | |
|---|---|
| [Beginner's guide](docs/HELP.md) | New to machine learning? Words, every option, scores, tuning, 19 examples, Kaggle datasets (also the UI's Help page) |
| [Reference](docs/REFERENCE.md) | Every setting, the API, the command line, outputs, server settings and security |
| [Known limits](docs/LIMITATIONS.md) | What Candor doesn't do well, and workarounds |
| [Roadmap](docs/ROADMAP.md) | What's next, and good first issues |
| [Changelog](docs/CHANGELOG.md) | What changed in each version |
| [Third-party licenses](docs/THIRD_PARTY.md) | Libraries and pretrained models, and their licenses |

---

## Contributing

Bug reports, ideas, docs and code are all welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md) and the good first
issues in the [roadmap](docs/ROADMAP.md). Please follow the [Code of Conduct](CODE_OF_CONDUCT.md). Security
problems: see [SECURITY.md](SECURITY.md), not public issues.

## License

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Candor installs or downloads other libraries and
pretrained models that keep their own licenses: see [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).
