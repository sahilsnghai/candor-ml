## What and why

<!-- What does this change, and why? Link the issue: "Fixes #123". -->

## How it was tested

- [ ] A test that fails before this change and passes after it
- [ ] `uv run ruff check .` and `uv run pytest -m "not slow"` pass
- [ ] `uv run pytest` (incl. slow tests) passes, if training, forecasting, serving or the UI changed
- [ ] No existing test was made weaker (if a test changed, say why here)

## Checklist

- [ ] Nothing is chosen, fitted or filled from the test rows
- [ ] CLI and API still run the same scripts
- [ ] Messages for users are plain English
- [ ] `docs/CHANGELOG.md` has a line under "Unreleased"; docs updated if behaviour changed
