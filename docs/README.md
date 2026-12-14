# Documentation

The main user guide (setup, every parameter, UI/API, troubleshooting) is the [project README](../README.md). This folder is for people working **on** the project.

| Document | Read it when you want to… |
|---|---|
| [HELP.md](HELP.md) | learn and use the tool as a beginner: words, every option and model, scores, tuning, 19 examples, Kaggle datasets (also the UI's **Help** page) |
| [PROJECT_MAP.md](PROJECT_MAP.md) | find where something lives, and how ingest → train → evaluate → API pass data along |
| [FEATURE.md](FEATURE.md) | see what the project can do today, and what's planned |
| [ISSUES.md](ISSUES.md) | know the open problems and risks before trusting or extending a result |
| [CHANGELOG.md](CHANGELOG.md) | see what changed in each version |
| [ARCHIVE.md](ARCHIVE.md) | understand past bugs, PyCaret workarounds and design decisions (don't undo them by accident) |
| [REVIEW.md](REVIEW.md) | read the full project review (Dec 2026) and the status of each point |
| [CLAUDE.md](CLAUDE.md) | contribute: commands, rules, style, gotchas (written for AI assistants, useful for humans too) |

## Quick start for contributors
```bash
uv sync
uv run pytest -m "not slow"     # 1 second
uv run uvicorn app.main:app --port 8000
```

## In one paragraph
Upload one clean table (optionally with columns joined in from other files, such as holidays or store details), pick the column to predict, and the pipeline does the rest:
1. Picks the test rows (randomly, per group, or by time), writes a data report and warns about columns that give the answer away.
2. Races several models with cross-validation (PyCaret for classification / regression; AutoGluon with TimesFM 3, Chronos, Toto and classic models for forecasts), then tunes and optionally combines the best.
3. For yes/no problems, picks the cut-off on the training data, and only when the gain is reliable.
4. Scores the model once on the untouched test rows, with 95% confidence ranges, fairness per group and drift checks.

New data is checked column by column before predicting, with drift warnings and optional reasons per row. Every run (CLI or UI) records its data, settings, code and versions and can be reproduced exactly. Finished runs can be put in use under a stable name, with real-life monitoring. Users have roles, and jobs survive server restarts.

**Use it for:** a quick, honest baseline on one table. **Don't** deploy its models without a person who understands the data checking them, especially with time-dependent data, repeated groups, rare classes or sensitive columns ([ISSUES.md](ISSUES.md)).
