"""
Checks the set-up and says in plain English what to fix: the Python version, the installed libraries and optional
extras, the downloaded forecasting models and configuration.json. It changes nothing and uses no internet.

    uv run python scripts/doctor.py

Prints one line per check: OK, FIX (something is wrong) or INFO (an optional part is not installed).
Exit code: 1 when there is a FIX line, 0 otherwise.
"""
import importlib.metadata
import importlib.util
import re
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


def installed_version(package: str):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def pinned_versions() -> dict:
    """The packages with an exact version in pyproject.toml. Not read with tomllib: Python 3.10 and older lack it."""
    return dict(re.findall(r'"([\w.-]+)==([\w.]+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8")))


def check_libraries():
    pins = pinned_versions()
    have = {package: installed_version(package) for package in pins}
    missing = [p for p in pins if have[p] is None] + [m for m in ("yaml", "fastapi") if not installed(m)]
    wrong = [f"{p} is {have[p]} but must be {pins[p]}" for p in pins if have[p] not in (None, pins[p])]
    problems = ([f"not installed: {', '.join(missing)}"] if missing else []) + wrong
    if problems:
        return False, f"{'; '.join(problems)}. {SYNC}"
    return True, "installed, with the pinned versions"


def check_extra(extra: str):
    if all(installed(m) for m in EXTRAS[extra][1]):
        return True, "installed"
    return None, f"not installed (optional). To add it, run: uv sync --extra {extra} --inexact"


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
    if not check_extra("timeseries")[0]:
        return None, "not checked, because forecasting is not installed"
    try:
        import yaml
        from forecasting import WEIGHTS, apply_model_cache_dir, hf_cached
    except Exception as e:   # a broken install can raise anything, e.g. ValueError: numpy.dtype size changed
        return False, f"can't be checked, because the libraries don't load ({type(e).__name__}: {e}). {SYNC}"
    apply_model_cache_dir()   # model_cache_dir in configuration.json, as the server uses
    try:
        params = yaml.safe_load((ROOT / "params.yaml").read_text()) or {}
    except (OSError, yaml.YAMLError) as e:
        return False, f"can't be checked, because params.yaml can't be read: {e}"
    wanted = [m for m in (params.get("forecast") or {}).get("models") or [] if m in WEIGHTS]
    missing = [m for m in wanted if not hf_cached(WEIGHTS[m])]
    if missing:
        return False, (f"not downloaded yet: {', '.join(missing)}. To download, "
                       "run: uv run python scripts/download_models.py")
    return True, f"downloaded: {', '.join(wanted)}" if wanted else "params.yaml uses none that need a download"


def main() -> int:
    checks = [("Python", check_python), ("Libraries", check_libraries)]
    checks += [(name, lambda extra=extra: check_extra(extra)) for extra, (name, _) in EXTRAS.items()]
    checks += [("Forecasting models", check_models), ("Settings", check_configuration)]
    failed = False
    for name, check in checks:
        ok, message = check()   # True: OK, False: FIX, None: INFO
        failed = failed or ok is False
        label = {True: "OK", False: "FIX", None: "INFO"}[ok]
        print(f"{label:<4} {name}: {' '.join(message.split())}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
