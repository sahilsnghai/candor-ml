# Candor

**AutoML that tells you the truth about your model.**

[![CI](https://github.com/sahilsnghai/candor-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/sahilsnghai/candor-ml/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/sahilsnghai/candor-ml)](https://github.com/sahilsnghai/candor-ml/releases/latest)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)

![Demo: pick the customer churn sample, press Start training, watch the model race fill in, read the verdict and the charts](docs/assets/demo.gif)

<sub>21 seconds, real speed except the training wait. [MP4 version](docs/assets/demo.mp4)</sub>

Give Candor a CSV and the column to predict. It builds, tests and explains a model on your own computer, in plain
English: yes/no and categories (classification), numbers (regression), and forecasts over time.
Its main job is to **tell you when a model isn't good enough**. It's made for people who don't write ML code, and for learners.

```bash
docker run --rm -p 127.0.0.1:8000:8000 -e AUTOML_INSECURE_NETWORK=true -v candor-data:/app/storage ghcr.io/sahilsnghai/candor-ml:latest
```

`AUTOML_INSECURE_NETWORK=true` only lets the server use a network address inside the container. It's safe here because
the port is published on `127.0.0.1` only, so just this computer can reach it. Don't use `-p 8000:8000` without login.

Open http://127.0.0.1:8000 and click **[Try it with sample data](#try-it)**. No data or setup needed.

---

## Try it

**With Docker** (the line above). Only this computer can open it: the port is published on `127.0.0.1`. That is
also why the line needs `AUTOML_INSECURE_NETWORK=true`: inside a container the server has to listen on all
addresses, and it refuses to do that without login unless you say so. Want other computers to reach it? Switch
login on first ([Reference, 14.8](docs/REFERENCE.md)). Your runs are kept in the Docker volume `candor-data`.
For forecasting, use the image `ghcr.io/sahilsnghai/candor-ml:latest-timeseries` (much bigger). With docker compose:
`docker compose up` (see `docker-compose.yml`).

**With uv** (Python): needs [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs Python 3.11
for you. LightGBM needs OpenMP: on a Mac run `brew install libomp` once (get Homebrew from [brew.sh](https://brew.sh));
on a minimal Linux (servers, slim containers) run `sudo apt install libgomp1` (most desktops already have it).

```bash
git clone https://github.com/sahilsnghai/candor-ml.git
cd candor-ml
uv sync                                     # installs everything (3-5 minutes the first time)
uv run python -m app.serve                  # then open http://127.0.0.1:8000
```

`pip install candor-ml` is **not** supported: Candor needs exact versions of PyCaret, scikit-learn and pandas
that are pinned in `uv.lock`. Use uv or Docker.

**Then:** on the new-run page, pick one of the sample tables under **Try it with sample data** (customer churn,
house prices, or daily shop sales with forecasting installed) and press **Start training**. A quick run takes
about 30 seconds. With your own data: drop in a CSV and follow the steps. Every option has a plain-English
explanation, and **Help** in the top bar is a full beginner's guide.

Something doesn't work? `uv run python scripts/doctor.py` checks the set-up and says what to fix.

Prefer the command line? One settings file, one command:

```bash
uv run python scripts/make_sample_data.py   # practice files in data/raw/
uv run dvc init -q                          # once
uv run dvc repro                            # trains with params.yaml; scores in reports/metrics.json
```

Forecasting (optional, about 1 GB):

```bash
uv sync --extra timeseries
uv run python scripts/download_models.py    # optional: download the pretrained models now, not on first use
```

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

## What it does

| | |
|---|---|
| **Problems** | Yes/no and multi-answer classification, regression, time-series forecasting (many series, covariates) |
| **Models** | Races up to 25 PyCaret models with cross-validation, tunes the best, optionally combines the top ones. Forecasts: 30 models incl. zero-shot Chronos, Toto and TimesFM |
| **Data checks** | Leak check on the training rows, free-text detection, mixed date formats, time and group splits that never mix train and test |
| **Results** | Exam scores with likely ranges, a no-skill check, the yes/no cut-off chosen honestly, fairness per group, reasons per prediction |
| **Use the model** | Predict a CSV or single rows, with column checks and drift warnings; download a `.zip` with working code |
| **Real data** | Kaggle Store Sales (1,782 daily series, 16 days ahead): about 23% better than repeating last week with the default models (RMSLE 0.457); about 30% (RMSLE 0.409) with TimesFM 3, which is opt-in and non-commercial |
| **Models in use** | Give a model a stable name, roll back, send real outcomes back and watch live quality |
| **Join files** | Add columns from other files (holidays, store details) by matching columns, also when predicting |
| **Run anywhere** | Web UI, REST API (docs at `/docs`), command line with DVC, Docker; optional login with roles |

---

## Screenshots

**Results:** a Store Sales forecast (1,782 series). The exam result in plain words first, then the scores.

![Candor's results page for a Store Sales forecast: the exam result in plain words, data notes and score cards](docs/assets/results.png)

**Start a run:** drop in a CSV. Candor guesses the column to predict, checks for leaks and walks you through the
settings step by step.

![New training run page with a churn dataset loaded, the step-by-step setup and the "Ready to train?" summary](docs/assets/new-run.png)

**Model race:** every model that competed, scored with cross-validation on the training rows, best first.

![Model race table ranking five models by F1 score, with training time in seconds](docs/assets/model-race.png)

**Charts:** each chart says in one line how to read it.

![Confusion matrix and feature importance charts for a customer churn model](docs/assets/charts.png)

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

## FAQ

**How is this different from using PyCaret or AutoGluon directly?**
Those are the engines Candor uses, and they're great. Candor adds what you'd otherwise wire up yourself: a web UI
with plain-English help, guardrails that are on by default (exam lock, no-skill check, careful cut-off, leak and
drift checks), and reproducible runs that are the same from the UI, the API and the command line. If you write
Python and want full control, use them directly.

**How is it different from MLJAR, H2O, or cloud AutoML (SageMaker Canvas, Vertex AI)?**
MLJAR and H2O are mature Python/Java AutoML libraries with strong reports. Candor is younger and smaller, and
focuses on beginners and on honest scores by default. Cloud AutoML runs on someone else's servers and needs your
data there; Candor runs only on your computer. See [How it compares](#how-it-compares).

**Does it send my data anywhere?**
No. Candor has no telemetry and uploads nothing. The only downloads are the pretrained forecasting models (Chronos,
Toto, TimesFM) from Hugging Face, once, the first time you use one. After that, runs work offline.

**Why Python 3.11 and older scikit-learn?**
PyCaret 3.3 needs them, and newer versions break it. Adding a second engine to get off this pin is on the
[roadmap](docs/ROADMAP.md). Docker hides the problem: the image has the right versions.

**Can I use it commercially?**
Yes, Candor is Apache-2.0. One optional forecasting model, TimesFM 3, is licensed by Google for non-commercial use
only, so it's off by default and Candor warns when you use it. It does help: on Kaggle Store Sales it takes the
forecast from about 23% to about 30% better than repeating last week. Details: [THIRD_PARTY.md](docs/THIRD_PARTY.md).

**Can I trust its scores?**
More than most, not blindly. The test rows never choose anything (a test checks this end to end), every model is
compared with a no-skill baseline, small exams are flagged, and each score has a likely range. But some leaks and
data problems can still get through, for example leaks that need two columns together. The full list is in
[LIMITATIONS.md](docs/LIMITATIONS.md).

**Is it production-ready?**
For building and testing models on your own computer: yes. The serving parts (models in use, the prediction
server, monitoring, accounts) work, but they're young and made for one machine. Test them carefully before you
rely on them.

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
