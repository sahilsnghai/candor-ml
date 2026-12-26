# Documentation

Start with the [project README](../README.md) (quick start and overview).

| Document | Read it when you want to… |
|---|---|
| [HELP.md](HELP.md) | learn and use the tool as a beginner: words, every option and model, scores, tuning, 19 examples, Kaggle datasets (also the UI's **Help** page) |
| [REFERENCE.md](REFERENCE.md) | look up every setting, the web UI and API, the command line, outputs, server settings and security |
| [LIMITATIONS.md](LIMITATIONS.md) | know what Candor can't do well yet, and the workarounds |
| [ROADMAP.md](ROADMAP.md) | see what's next and pick a good first issue |
| [THIRD_PARTY.md](THIRD_PARTY.md) | check the licenses of the libraries and pretrained models |
| [CHANGELOG.md](CHANGELOG.md) | see what changed in each version |

## Quick start for contributors
```bash
uv sync
uv run pytest -m "not slow"     # 1 second
uv run python -m app.serve
```

## In one paragraph
Upload one clean table (optionally with columns joined in from other files, such as holidays or store details), pick the column to predict, and the pipeline does the rest:
1. Picks the test rows (randomly, per group, or by time), writes a data report and warns about columns that give the answer away.
2. Races several models with cross-validation (PyCaret for classification / regression; AutoGluon with TimesFM 3, Chronos, Toto and classic models for forecasts), then tunes and optionally combines the best.
3. For yes/no problems, picks the cut-off on the training data, and only when the gain is reliable.
4. Scores the model once on the untouched test rows, with 95% confidence ranges, fairness per group and drift checks.

New data is checked column by column before predicting, with drift warnings and optional reasons per row. Every run (CLI or UI) records its data, settings, code and versions and can be reproduced exactly. Finished runs can be put in use under a stable name, with real-life monitoring. Users have roles, and jobs survive server restarts.

**Use it for:** a quick, honest baseline on one table. **Don't** deploy its models without a person who understands the data checking them, especially with time-dependent data, repeated groups, rare classes or sensitive columns ([LIMITATIONS.md](LIMITATIONS.md)).
