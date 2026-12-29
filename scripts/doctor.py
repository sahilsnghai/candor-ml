"""
Checks the set-up and says in plain English what to fix: the Python version, the installed libraries and optional
extras, the downloaded forecasting models and configuration.json. It changes nothing and uses no internet.

    uv run python scripts/doctor.py

Prints one line per check. Exit code: 0 when all are OK, 1 otherwise.
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

PYTHON = (3, 11)   # requires-python in pyproject.toml
SYNC = "Run: uv sync, and then: uv run python scripts/doctor.py"   # uv run uses the project's own Python
# extra in pyproject.toml -> (what it adds, the modules it installs)
EXTRAS = {
    "timeseries": ("Forecasting", ("autogluon.timeseries", "timesfm")),
    "shap": ("SHAP", ("shap",)),
    "tracking": ("MLflow", ("mlflow",)),
}


def installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ImportError:   # the package around it is missing
        return False


def check_python():
    have = ".".join(map(str, sys.version_info[:3]))
    if sys.version_info[:2] != PYTHON:
        return False, f"this is Python {have}, but Candor needs 3.11. {SYNC}"
    return True, have


def check_libraries():
    missing = [m for m in ("pycaret", "sklearn", "pandas", "yaml", "fastapi") if not installed(m)]
    if missing:
        return False, f"not installed: {', '.join(missing)}. {SYNC}"
    return True, "installed"


def check_extra(extra: str):
    if all(installed(m) for m in EXTRAS[extra][1]):
        return True, "installed"
    return False, f"not installed (optional). To add it, run: uv sync --extra {extra} --inexact"


def check_configuration():
    import settings
    path = settings.config_file()
    try:
        settings.load()
    except (settings.SettingsError, OSError) as e:
        return False, str(e)
    return True, str(path) if path.exists() else f"no {path.name}, so the default settings are used"


def check_models():
    """The pretrained models that params.yaml uses: the ones scripts/download_models.py gets by default."""
    try:
        import yaml
        from forecasting import WEIGHTS, apply_model_cache_dir, hf_cached
    except ImportError as e:
        return False, f"can't be checked, because {e.name} is not installed. {SYNC}"
    apply_model_cache_dir()   # model_cache_dir in configuration.json, as the server uses
    try:
        params = yaml.safe_load((ROOT / "params.yaml").read_text()) or {}
    except (OSError, yaml.YAMLError) as e:
        return False, f"can't be checked, because params.yaml can't be read: {e}"
    wanted = [m for m in (params.get("forecast") or {}).get("models") or [] if m in WEIGHTS]
    missing = [m for m in wanted if not hf_cached(WEIGHTS[m])]
    if missing:
        first = "" if check_extra("timeseries")[0] else "install forecasting first, then "
        return False, (f"not downloaded yet: {', '.join(missing)}. To download, {first}"
                       "run: uv run python scripts/download_models.py")
    return True, f"downloaded: {', '.join(wanted)}" if wanted else "params.yaml uses none that need a download"


def main() -> int:
    checks = [("Python", check_python), ("Libraries", check_libraries)]
    checks += [(name, lambda extra=extra: check_extra(extra)) for extra, (name, _) in EXTRAS.items()]
    checks += [("Forecasting models", check_models), ("Settings", check_configuration)]
    all_ok = True
    for name, check in checks:
        ok, message = check()
        all_ok = all_ok and ok
        print(f"{'OK ' if ok else 'FIX'}  {name}: {' '.join(message.split())}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
