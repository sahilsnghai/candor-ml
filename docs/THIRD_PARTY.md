# Third-party software and models

Candor is licensed under Apache-2.0 (see [LICENSE](../LICENSE)). It **does not include** any third-party code or
model weights: the libraries below are installed by `uv sync` (or `pip`), and the pretrained forecasting models are
downloaded from Hugging Face the first time you use one. Each keeps its own license.

Checked on 2026-12-26: package licenses from each package's published metadata (PyPI), model licenses from the
model's page on Hugging Face (`https://huggingface.co/api/models/<name>`) and, for TimesFM, Google's own repository.
Licenses can change between versions: check again before you rely on this list for a release.

## ⚠️ Read this first: one model is non-commercial

| Model | License | What it means for you |
|---|---|---|
| **TimesFM 3** (`timesfm3`, weights `google/timesfm-3.0-pytorch`) | [TimesFM Non-Commercial License v1.0](https://huggingface.co/google/timesfm-3.0-pytorch/blob/main/LICENSE) | Only for non-commercial, non-production use: testing, research, learning. **Not** for paid work, client deliverables or a live system, including its forecasts used in commercial decisions. Google's [repository](https://github.com/google-research/timesfm#license-notice-for-pretrained-weights) says commercial use is only allowed through Google Cloud (BigQuery ML). |

Because of this, Candor **never picks TimesFM 3 for you**: it is not in the defaults or presets, the model picker
says "non-commercial use only", and a run that uses it shows a warning with the results. The `timesfm` Python
package itself (the code) is Apache-2.0, and TimesFM weights up to version 2.5 are Apache-2.0.

Every other model and library below allows commercial use.

## Sample data shipped with Candor

`app/samples/churn.csv`, `house.csv` and `sales.csv` (the "Try it with sample data" buttons) are **synthetic**: made up by
`scripts/make_sample_data.py` with a fixed random seed, not taken from any real person or company. They are part of
Candor and under its Apache-2.0 license.

## Pretrained forecasting models (downloaded on first use, never shipped)

| Model id in Candor | Hugging Face repo | License |
|---|---|---|
| `chronos_bolt_tiny`, `chronos_bolt_small`, `chronos_bolt_base` | `autogluon/chronos-bolt-tiny`, `-small`, `-base` | Apache-2.0 |
| `chronos2_small`, `chronos2` | `autogluon/chronos-2-small`, `autogluon/chronos-2` | Apache-2.0 |
| `toto2_small`, `toto2` | `Datadog/Toto-2.0-22m`, `Datadog/Toto-2.0-313m` | Apache-2.0 |
| `timesfm3` | `google/timesfm-3.0-pytorch` | **TimesFM Non-Commercial License v1.0** (see above) |

## Direct dependencies

| Package | Version | License | Used for |
|---|---|---|---|
| pycaret | 3.3.2 (pinned) | MIT | classification and regression |
| scikit-learn | 1.4.2 (pinned) | BSD-3-Clause | models and metrics |
| numpy | 1.26.4 (pinned) | BSD-3-Clause | numbers |
| pandas | 2.1.4 (pinned) | BSD-3-Clause | tables |
| dvc | ≥ 3.0 | Apache-2.0 | reproducible CLI runs |
| pyyaml | ≥ 6.0 | MIT | settings files |
| six | any | MIT | needed by PyCaret |
| fastapi | ≥ 0.110 | MIT | web server and API |
| uvicorn | ≥ 0.29 | BSD-3-Clause | web server |
| python-multipart | ≥ 0.0.9 | Apache-2.0 | file uploads |

## Optional extras (only if you install them)

| Extra | Packages | License |
|---|---|---|
| `timeseries` | autogluon.timeseries, chronos-forecasting, gluonts, huggingface-hub, transformers | Apache-2.0 |
| | timesfm (code) | Apache-2.0 (the TimesFM 3 **weights** are non-commercial, see above) |
| | torch | BSD-3-Clause |
| `extra-models` | xgboost, catboost | Apache-2.0 |
| `shap` | shap | MIT |
| `tracking` | mlflow-skinny | Apache-2.0 |

## Development tools (not needed to use Candor)

| Package | License |
|---|---|
| pytest | MIT |
| httpx | BSD-3-Clause |
| playwright | Apache-2.0 |

## Packages that come in through other packages

A full scan of the installed packages found no license that forbids commercial use. A few that DVC (Git support,
pipeline graph) brings in are GPL-family; all are either dual-licensed or allow use as a library:

| Package | Comes in through | License | Note |
|---|---|---|---|
| pygit2 | dvc → scmrepo | GPL-2.0 with a linking exception | The exception allows using it from other programs under any license. |
| grandalf | dvc | GPL-2.0 or EPL-1.0 (your choice) | |
| asyncssh | dvc → scmrepo | EPL-2.0 or GPL-2.0+ (your choice) | |
| dulwich | dvc → scmrepo | Apache-2.0 or GPL-2.0+ (your choice) | |
| category_encoders | pycaret | BSD-3-Clause | Its package classifier says "Other/Proprietary", but the license text is BSD-3-Clause. |

Candor only depends on these at run time and does not copy them, so they don't change Candor's own license. If you
**publish a Docker image** built from the Dockerfile, the image contains these packages: include their license texts
and, for the GPL-family ones, say where their source code is (the licenses ask for that when you distribute copies).
