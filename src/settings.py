"""
Runtime settings for the server, the model server, the scripts and the pipeline (not the ML settings:
those are in params.yaml).

Read in this order, later wins:
  1. the defaults below
  2. configuration.json in the project folder, or the file named by AUTOML_CONFIG
  3. environment variables AUTOML_<KEY> (e.g. AUTOML_MAX_JOBS=2), handy for Docker and CI

Relative paths in the file are relative to the file's own folder. See configuration.example.json
for every key with an explanation.
"""
import json
import os
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent

# key -> default. None means "not set". Paths are strings here and become absolute Paths in load().
DEFAULTS = {
    "host": "127.0.0.1",              # where the server listens; 127.0.0.1 = only this computer
    "port": 8000,
    "model_server_port": 8001,
    "workers": 1,                     # uvicorn worker processes for the main server
    "insecure_network": False,        # allow a network address without login (prints a loud warning)
    "storage_dir": "storage",         # uploads, runs, job database, users file
    "data_dirs": ["data"],            # folders a settings file may read data from (besides uploads)
    "allow_any_path_for_admins": False,   # admins may read files outside data_dirs
    "users_file": None,               # default: <storage_dir>/users.json
    "api_token": None,                # one shared admin token (prefer user accounts)
    "cors_origins": [],               # other web sites allowed to call the API from a browser
    "max_upload_mb": 200,
    "max_jobs": 1,                    # trainings at the same time
    "keep_days": None,                # delete old finished runs / unused datasets at start
    "model_cache_size": 5,            # loaded models kept in memory per server process
    "model_cache_dir": None,          # where forecast model weights are downloaded (default: Hugging Face's)
    "mlflow_uri": None,               # log every run to MLflow
    "params_file": "params.yaml",     # default ML settings for the UI and API
}
PATH_KEYS = {"storage_dir", "users_file", "model_cache_dir", "params_file"}
# old environment variable names that keep working
ENV_ALIASES = {"storage_dir": "AUTOML_STORAGE", "max_jobs": "AUTOML_MAX_JOBS"}
TYPES = {"host": str, "port": int, "model_server_port": int, "workers": int, "insecure_network": bool,
         "storage_dir": str, "data_dirs": list, "allow_any_path_for_admins": bool, "users_file": str,
         "api_token": str, "cors_origins": list, "max_upload_mb": (int, float), "max_jobs": int,
         "keep_days": (int, float), "model_cache_size": int, "model_cache_dir": str, "mlflow_uri": str,
         "params_file": str}


class SettingsError(ValueError):
    pass


def version() -> str:
    """Candor's version: the one in pyproject.toml."""
    import tomllib
    return tomllib.loads((CODE_ROOT / "pyproject.toml").read_text())["project"]["version"]


def env_name(key: str) -> str:
    return ENV_ALIASES.get(key, f"AUTOML_{key.upper()}")


def _from_env(key: str, text: str):
    """Environment variables are text: turn them into the key's type."""
    kind = TYPES[key]
    try:
        if kind is bool:
            if text.strip().lower() not in ("1", "0", "true", "false", "yes", "no"):
                raise ValueError
            return text.strip().lower() in ("1", "true", "yes")
        if kind is list:
            return [x.strip() for x in text.split(",") if x.strip()]
        if kind is int:
            return int(text)
        if kind == (int, float):
            return float(text)
        return text
    except ValueError:
        raise SettingsError(f"{env_name(key)}={text!r} is not valid: it must be "
                            f"{_kind_text(kind)}. Fix or unset the environment variable.") from None


def _kind_text(kind) -> str:
    return {bool: "true or false", list: "a list", int: "a whole number", str: "text"}.get(kind, "a number")


def config_file() -> Path:
    return Path(os.environ.get("AUTOML_CONFIG") or CODE_ROOT / "configuration.json")


def load(path: Path = None) -> dict:
    """All settings as a dict, paths made absolute. Raises SettingsError with a plain message."""
    path = Path(path) if path else config_file()
    out = dict(DEFAULTS)
    base = {}   # key -> folder its relative paths start from: the file's folder for values from the file
    if path.exists():
        try:
            data = json.loads(path.read_text())
        except ValueError as e:
            raise SettingsError(f"{path} is not valid JSON ({e}). Compare it with configuration.example.json.") from None
        if not isinstance(data, dict):
            raise SettingsError(f"{path} must contain one JSON object, like {{\"max_jobs\": 1}}")
        data.pop("_comment", None)
        unknown = sorted(set(data) - set(DEFAULTS))
        if unknown:
            raise SettingsError(f"{path}: unknown setting(s) {unknown}. Known settings: {sorted(DEFAULTS)}")
        for k, v in data.items():
            ok = v is None or (isinstance(v, TYPES[k]) and not (isinstance(v, bool) and TYPES[k] is not bool))
            if not ok:
                raise SettingsError(f"{path}: '{k}' must be {_kind_text(TYPES[k])} (or null), got {v!r}")
        out.update(data)
        base = {k: path.resolve().parent for k in data}
    for k in DEFAULTS:
        text = os.environ.get(env_name(k))
        if text is not None and text != "":
            out[k] = _from_env(k, text)
            base.pop(k, None)   # environment values: relative to the project folder
    for k in ("data_dirs", "cors_origins"):
        out[k] = list(out[k] or [])
        if not all(isinstance(x, str) for x in out[k]):
            raise SettingsError(f"'{k}' must be a list of text values")

    def absolute(p, key):
        p = Path(p).expanduser()
        return (p if p.is_absolute() else base.get(key, CODE_ROOT) / p).resolve()

    for k in PATH_KEYS:
        if out[k] is not None:
            out[k] = absolute(out[k], k)
    out["data_dirs"] = [absolute(d, "data_dirs") for d in out["data_dirs"]]
    if out["users_file"] is None:
        out["users_file"] = out["storage_dir"] / "users.json"
    out["config_file"] = path if path.exists() else None
    return out
