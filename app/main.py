"""
REST API + web UI for the pipeline.

Start:   uv run python -m app.serve        (app/serve.py: host, port from configuration.json)
Open:    http://127.0.0.1:8000          (UI)
Docs:    http://127.0.0.1:8000/docs     (interactive API docs)

Every training job runs the SAME scripts as `dvc repro` (src/ingest.py, src/train.py,
src/evaluate.py) in its own folder storage/runs/<job_id>/, so jobs never overwrite each other
or your DVC workspace.

Settings: configuration.json (or the file named by AUTOML_CONFIG), then AUTOML_<KEY> environment
variables. Every key is listed in configuration.example.json and src/settings.py.
"""
import copy
import importlib.util
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import yaml
from fastapi import Body, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from app.jobstore import JobStore, worker_alive
from app.options import all_options
from app.serve import is_local, same_origin
from app.serving import ModelCache, Registry, drift_flags, log_unexpected, monitor_report, rows_response
from app.users import LOCAL, Users, can_change, can_see

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT / "src"))
from checks import data_errors, data_quality, leakage_report, parse_time  # noqa: E402
from checks import looks_like_id as looks_like_id_column  # noqa: E402
from storage_cleanup import cleanup  # noqa: E402
from utils import LOWER_IS_BETTER, config_errors  # noqa: E402
import settings  # noqa: E402

try:
    CONFIG = settings.load()
except settings.SettingsError as e:   # stop with the plain message, not a traceback
    raise SystemExit(f"Settings problem: {e}")
STORAGE = CONFIG["storage_dir"]
# PyCaret writes logs.log into the current folder when a model is loaded in this process: keep it in storage/
os.environ.setdefault("PYCARET_CUSTOM_LOGGING_PATH", str(STORAGE / "pycaret.log"))
DATASETS, RUNS = STORAGE / "datasets", STORAGE / "runs"
DATASETS.mkdir(parents=True, exist_ok=True)
RUNS.mkdir(parents=True, exist_ok=True)
MAX_PARALLEL_JOBS = CONFIG["max_jobs"]
MAX_UPLOAD_MB = float(CONFIG["max_upload_mb"])
API_TOKEN = CONFIG["api_token"] or None
CORS_ORIGINS = CONFIG["cors_origins"]
KEEP_DAYS = CONFIG["keep_days"]
PARAMS_FILE = CONFIG["params_file"]
# stage processes inherit these, so CLI-only settings (MLflow, model downloads) follow the configuration too
if CONFIG["mlflow_uri"]:
    os.environ.setdefault("AUTOML_MLFLOW_URI", CONFIG["mlflow_uri"])
if CONFIG["model_cache_dir"]:
    os.environ.setdefault("HF_HOME", str(CONFIG["model_cache_dir"]))
STAGES = ["ingest", "train", "evaluate"]

app = FastAPI(
    title="Candor API",
    description="Upload a CSV or Excel (.xlsx) file, send params (same shape as params.yaml) as JSON or YAML, "
                "and train in the background. Poll the job for live progress and results.",
    version=settings.version(),
)
if CORS_ORIGINS:
    app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])


USERS = Users(CONFIG["users_file"], API_TOKEN)
OPEN_PATHS = ("/api/health", "/api/auth", "/api/logout")
COOKIE = "automl_token"
# viewers are read-only, but may predict (it changes nothing)
# (feedback: a viewer may send outcomes with the model's feedback key; the route checks it)
# (POST /api/samples/<key> adds a dataset, like an upload: not for viewers, but any editor may)
VIEWER_POST_OK = re.compile(r"^/api/(jobs/[^/]+/predict(-rows)?|models/[^/]+/(predict-rows|feedback))$")
ADMIN_ONLY = re.compile(r"^/api/(storage/|users)")
OWNED = re.compile(r"^/api/(jobs|datasets)/([^/]+)")


def same_site(request: Request) -> bool:
    return same_origin(request, CORS_ORIGINS)


def user_of(request: Request) -> dict:
    return getattr(request.state, "user", LOCAL)


def owner_of(kind: str, item_id: str):
    """(exists, owner) of a job or dataset."""
    if kind == "jobs":
        j = jobs.store.get(item_id)
        return (j is not None, (j or {}).get("owner"))
    m = read_json(DATASETS / item_id / "meta.json")
    return (m is not None, (m or {}).get("owner"))


INSECURE_NETWORK = bool(CONFIG["insecure_network"])
NOT_LOCAL = ("This server has no login, so it only answers this computer. To use it from other computers, "
             "switch login on (python scripts/users.py add NAME --role admin, or api_token in configuration.json) "
             "and restart it; or set insecure_network: true if you fully trust the network.")


@app.middleware("http")
async def require_user(request: Request, call_next):
    """With users (scripts/users.py) or AUTOML_API_TOKEN, /api/* needs a token (header X-API-Key or the
    automl_token cookie). The UI page and /api/health stay open so the UI can load and ask for it.
    Roles and ownership are checked here, in one place, for every job / dataset URL."""
    path, method = request.url.path, request.method
    # SEC-3: without login, everyone is an admin, so only this computer may connect (unless explicitly allowed),
    # however the server was started (python -m app.serve refuses a network address up front)
    if not USERS.enabled and not INSECURE_NETWORK and not is_local(request.client.host if request.client else ""):
        return JSONResponse({"detail": NOT_LOCAL}, status_code=403)
    # SEC-4: a change (POST, DELETE ...) must come from this server's own pages, an allowed site (cors_origins),
    # or a program (curl, scripts: they send no Origin). Otherwise any web page you visit could make your browser
    # send one: with login off no cookie is needed at all, and SameSite cookies still flow between ports of one host.
    if path.startswith("/api/") and method not in ("GET", "HEAD", "OPTIONS") and not same_site(request):
        return JSONResponse({"detail": "refused: this change came from another web site. Use the app's own pages, "
                                       "or add that site to cors_origins in configuration.json"}, status_code=403)
    if not path.startswith("/api/") or path in OPEN_PATHS:
        return await call_next(request)
    token = request.headers.get("x-api-key") or request.cookies.get(COOKIE) or ""
    user = USERS.resolve(token)
    if not user:
        return JSONResponse({"detail": "login required: send your access token"}, status_code=401)
    request.state.user = user
    writes = method not in ("GET", "HEAD", "OPTIONS")
    if ADMIN_ONLY.match(path) and user["role"] != "admin":
        return JSONResponse({"detail": "only an admin can do this"}, status_code=403)
    if writes and user["role"] == "viewer" and not VIEWER_POST_OK.match(path):
        return JSONResponse({"detail": "your role is 'viewer': you can look and predict, not change things"},
                            status_code=403)
    ids = []
    if m := OWNED.match(path):
        ids = [(m[1], m[2])]
    elif path == "/api/compare":
        ids = [("jobs", i) for i in request.query_params.get("ids", "").split(",") if i]
    for kind, item in ids:
        exists, owner = owner_of(kind, item)
        if exists and not can_see(user, owner):   # 404, so other people's ids aren't revealed
            return JSONResponse({"detail": f"{kind[:-1]} '{item}' not found"}, status_code=404)
        if exists and writes and not VIEWER_POST_OK.match(path) and not can_change(user, owner):
            return JSONResponse({"detail": "this belongs to another user"}, status_code=403)
    return await call_next(request)


def https(request: Request) -> bool:
    return request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "").lower() == "https"


@app.post("/api/auth", tags=["system"], summary="Log in: check an access token and keep it in a secure cookie")
def check_token(request: Request, token: str = Body(..., embed=True)):
    """The cookie is set by the server (SEC-4): HttpOnly (page scripts can't read the token), SameSite=Strict
    (other sites can't send it) and Secure over HTTPS. Programs can keep sending the X-API-Key header instead."""
    user = USERS.resolve(token)
    if not user:
        raise HTTPException(401, "wrong token")
    res = JSONResponse({"ok": True, "user": user})
    res.set_cookie(COOKIE, token, httponly=True, samesite="strict", secure=https(request), path="/",
                   max_age=30 * 86400)
    return res


@app.post("/api/logout", tags=["system"], summary="Log out (removes the login cookie)")
def logout(request: Request):
    res = JSONResponse({"ok": True})
    res.delete_cookie(COOKIE, path="/", httponly=True, samesite="strict", secure=https(request))
    return res


@app.get("/api/me", tags=["system"], summary="Who am I (name, role) and is login switched on")
def me(request: Request):
    return {**user_of(request), "auth_enabled": USERS.enabled}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id(prefix: str) -> str:
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except Exception:
        return default


def write_json(path: Path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str))
    tmp.replace(path)


def clean(v):
    """Make pandas/numpy values JSON-safe (NaN -> None)."""
    if isinstance(v, float) and v != v:
        return None
    if hasattr(v, "item"):
        return clean(v.item())
    return v


# =====================================================================
# Datasets
# =====================================================================


def profile(df: pd.DataFrame) -> list:
    cols = []
    n = len(df)
    for c in df.columns:
        s = df[c]
        numeric = pd.api.types.is_numeric_dtype(s)
        nunique = int(s.nunique(dropna=True))
        looks_like_id = looks_like_id_column(s, c)   # the same rule ingest uses (data.drop_ids, ML-8)
        if numeric and nunique > 20:
            suggested = "regression"
        else:
            suggested = "classification"
        looks_like_date = False
        if not numeric and nunique > 1:
            sample = s.dropna().astype(str).head(200)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                looks_like_date = bool(parse_time(sample).notna().mean() > 0.9)   # several formats are fine
        cols.append({
            "name": c,
            "kind": "number" if numeric else "text",
            "dtype": str(s.dtype),
            "unique": nunique,
            "missing": int(s.isna().sum()),
            "missing_pct": round(100 * float(s.isna().mean()), 1) if n else 0.0,
            "examples": [clean(x) for x in s.dropna().unique()[:5]],
            "suggested_task": suggested,
            "looks_like_id": looks_like_id,
            "looks_like_date": looks_like_date,
            "top_values": ({str(k): int(v) for k, v in s.value_counts().head(10).items()}
                           if nunique <= 20 else None),
        })
    return cols


def dataset_meta(dataset_id: str) -> dict:
    meta = read_json(DATASETS / dataset_id / "meta.json")
    if not meta:
        raise HTTPException(404, f"dataset '{dataset_id}' not found")
    return meta


async def save_upload(file: UploadFile, dest: Path) -> int:
    """Streams an upload to disk in 1 MB pieces and stops at AUTOML_MAX_UPLOAD_MB,
    so a huge file can't fill the server's memory."""
    limit, size = MAX_UPLOAD_MB * 1024 * 1024, 0
    with open(dest, "wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"file is larger than the {MAX_UPLOAD_MB:g} MB limit "
                                         "(set AUTOML_MAX_UPLOAD_MB to change it)")
            out.write(chunk)
    return size


TARGET_NAME = re.compile(r"^(target|label|labels|class|y|outcome|result|churn|churned|exited|survived|"
                         r"default|fraud|is_fraud|price|saleprice|sales|attrition|response|converted)$", re.I)


def guess_target(cols: list) -> str:
    """A column named like a typical answer (churn, label, price...), else the last non-ID column."""
    named = [c["name"] for c in cols if TARGET_NAME.match(str(c["name"]).strip())]
    if named:
        return named[0]
    usable = [c["name"] for c in cols if not c["looks_like_id"]]
    return (usable or [c["name"] for c in cols])[-1]


def read_upload(path: Path) -> pd.DataFrame:
    """The uploaded file as a table, or a 400 with a plain message (never a raw library error)."""
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        raise HTTPException(400, "the file is empty: it needs a header row (column names) and at least one row")
    except UnicodeDecodeError:
        raise HTTPException(400, "this doesn't look like a CSV text file (is it an Excel or zip file? "
                                 "Save it as CSV first)")
    except Exception as e:
        raise HTTPException(400, f"could not read the file as CSV: {str(e).splitlines()[0][:200]}. "
                                 "Check that it is a comma-separated text file with a header row")
    if df.empty:
        raise HTTPException(400, "the file has column names but no rows: there is nothing to learn from")
    if df.shape[1] < 2:
        raise HTTPException(400, "need at least 2 columns (the column to predict and at least one other). "
                                 "If the file uses ; or tabs between values, save it with commas")
    return df


def excel_to_csv(source: Path, dest: Path, sheet: Optional[str] = None) -> dict:
    """Flatten one Excel sheet into the same CSV format used by all pipeline stages."""
    try:
        # XLSX files are ZIP archives. Bound the expanded size before parsing to avoid
        # making a small compressed upload use arbitrarily large amounts of memory.
        with zipfile.ZipFile(source) as archive:
            if sum(item.file_size for item in archive.infolist()) > MAX_UPLOAD_MB * 1024 * 1024 * 20:
                raise HTTPException(413, "the Excel file expands to too much data; save a smaller sheet as CSV")
        with pd.ExcelFile(source, engine="openpyxl") as workbook:
            sheets = workbook.sheet_names
            if not sheets:
                raise HTTPException(400, "the Excel file has no worksheets")
            chosen = sheets[0] if sheet is None else sheet
            if chosen not in sheets:
                raise HTTPException(400, "that worksheet was not found in the Excel file; choose an existing sheet name")
            df = workbook.parse(chosen)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, "could not read the Excel file; open it in Excel and save a valid .xlsx file") from None
    if df.empty:
        raise HTTPException(400, "the Excel worksheet has no data rows; choose a sheet with column names and data")
    df.to_csv(dest, index=False)
    return {"sheet": chosen, "sheets": sheets}


async def save_table_upload(file: UploadFile, path: Path, sheet: Optional[str] = None) -> tuple[int, dict]:
    """Apply the upload limit to the original file, then normalize Excel to CSV on disk."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix == ".xls":
        raise HTTPException(400, "older Excel .xls files are not supported; save the file as .xlsx or CSV")
    if suffix != ".xlsx":
        if sheet is not None:
            raise HTTPException(400, "sheet selection is only available for Excel .xlsx files")
        return await save_upload(file, path), {}
    source = path.with_suffix(".xlsx")
    try:
        size = await save_upload(file, source)
        meta = await run_in_threadpool(excel_to_csv, source, path, sheet)
        return size, meta
    except Exception:
        path.unlink(missing_ok=True)
        raise
    finally:
        source.unlink(missing_ok=True)


def dataset_from_file(path: Path, filename: str, size: int, owner: str) -> dict:
    df = read_upload(path)
    columns = profile(df)
    return {
        "dataset_id": path.parent.name,
        "filename": filename,
        "path": str(path),
        "rows": int(df.shape[0]),
        "columns_count": int(df.shape[1]),
        "size_kb": round(size / 1024, 1),
        "uploaded_at": now(),
        "owner": owner,
        "columns": columns,
        "suggested_target": guess_target(columns),
        "preview": json.loads(df.head(15).to_json(orient="records")),
    }


@app.post("/api/datasets", tags=["datasets"], summary="Upload a CSV or Excel file")
async def upload_dataset(request: Request, file: UploadFile = File(..., description="CSV or Excel .xlsx file with a header row"),
                         sheet: Optional[str] = Query(None, description="Excel worksheet name; defaults to the first sheet")):
    dataset_id = new_id("ds")
    folder = DATASETS / dataset_id
    folder.mkdir(parents=True)
    path = folder / "data.csv"
    try:   # any failure, expected or not, leaves no half-made dataset behind (DATA-4)
        size, table_meta = await save_table_upload(file, path, sheet)
        if not size:
            raise HTTPException(400, "the file is empty: it needs a header row (column names) and at least one row")
        # reading and profiling a big file takes seconds: do it in a worker thread so the server keeps answering (REL-2)
        meta = await run_in_threadpool(dataset_from_file, path, file.filename, size, user_of(request)["name"])
        meta.update(table_meta)
        write_json(folder / "meta.json", meta)
    except HTTPException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    except Exception as e:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(400, f"could not use this file: {str(e).splitlines()[0][:200]}") from None
    return meta


# Built-in practice data (made by scripts/make_sample_data.py) so a first-time user can try a run with one click.
# "settings" are form keys the UI fills in; "needs" is a module that must be installed (forecasting is optional).
SAMPLES_DIR = Path(__file__).parent / "samples"
SAMPLES = {
    "churn": {"file": "churn.csv", "label": "Customer churn", "task": "classification", "target": "churn",
              "help": "Will a customer leave? A yes/no question (classification).",
              "settings": {"reports.plots": ["confusion_matrix", "feature"]}},   # the quick preset has no charts
    "house": {"file": "house.csv", "label": "House prices", "task": "regression", "target": "price_lakh",
              "help": "What will a house sell for? A number (regression).",
              "settings": {"reports.plots": ["error", "feature"]}},
    "sales": {"file": "sales.csv", "label": "Daily shop sales", "task": "forecast", "target": "sales",
              "help": "How much will 3 shops sell in the next 14 days? (forecasting)",
              "settings": {"forecast.time_column": "date", "forecast.id_column": "shop", "forecast.horizon": 14,
                           "forecast.covariates": ["onpromotion"]},
              "needs": "autogluon.timeseries"},
}


def sample_available(s: dict) -> bool:
    if not s.get("needs"):
        return True
    try:
        return importlib.util.find_spec(s["needs"]) is not None
    except ModuleNotFoundError:   # the parent package (autogluon) isn't installed
        return False


@app.get("/api/samples", tags=["datasets"], summary="Built-in practice datasets")
def list_samples():
    return [{"key": k, "label": s["label"], "help": s["help"], "task": s["task"], "available": sample_available(s)}
            for k, s in SAMPLES.items()]


@app.post("/api/samples/{key}", tags=["datasets"], summary="Copy a practice dataset into your datasets")
def use_sample(key: str, request: Request):
    """Same result as uploading the file yourself, plus `sample`: the target, task and settings to fill in."""
    s = SAMPLES.get(key)
    if not s:
        raise HTTPException(404, f"no practice dataset called '{key}'. Choose one of: {', '.join(SAMPLES)}")
    if not sample_available(s):
        raise HTTPException(400, "this practice dataset needs forecasting, which isn't installed here. "
                                 "Install it with: uv sync --extra timeseries --inexact")
    folder = DATASETS / new_id("ds")
    folder.mkdir(parents=True)
    path = folder / "data.csv"
    shutil.copy(SAMPLES_DIR / s["file"], path)
    meta = dataset_from_file(path, s["file"], path.stat().st_size, user_of(request)["name"])
    write_json(folder / "meta.json", meta)
    return {**meta, "sample": {"key": key, "task": s["task"], "target": s["target"], "settings": s["settings"]}}


@app.get("/api/datasets", tags=["datasets"], summary="List uploaded datasets")
def list_datasets(request: Request):
    out, user = [], user_of(request)
    for f in sorted(DATASETS.glob("*/meta.json"), reverse=True):
        m = read_json(f, {})
        if not can_see(user, m.get("owner")):
            continue
        out.append({k: m.get(k) for k in ("dataset_id", "filename", "rows", "columns_count", "uploaded_at", "path")})
    return out


@app.get("/api/datasets/{dataset_id}", tags=["datasets"], summary="Dataset details, column profile and preview")
def get_dataset(dataset_id: str):
    return dataset_meta(dataset_id)


@app.get("/api/datasets/{dataset_id}/checks", tags=["datasets"],
         summary="Leakage check: how well each column predicts the target on its own")
def dataset_checks(dataset_id: str, target: str, task: str = Query("classification", pattern="^(classification|regression|forecast)$"),
                   threshold: float = Query(0.98, gt=0.5, le=1)):
    """Runs on (a sample of) the whole file, before any training, so the UI can warn early.
    The pipeline repeats the check on the training rows only."""
    meta = dataset_meta(dataset_id)
    df = pd.read_csv(meta["path"])
    if target not in df.columns:
        raise HTTPException(422, f"target '{target}' is not a column of this dataset")
    try:
        # a forecast predicts the future of the target itself, so "one column predicts it" isn't a leak
        report = [] if task == "forecast" else leakage_report(df, target, task, threshold=threshold)
        quality = data_quality(df, target, "regression" if task == "forecast" else task)
    except Exception as e:
        raise HTTPException(422, f"check failed: {e}")
    return {"target": target, "task": task, "threshold": threshold, "columns": report,
            "suspicious": [r["column"] for r in report if r["suspicious"]], "quality": clean_deep(quality)}


def clean_deep(v):
    """numpy numbers -> plain JSON numbers, recursively."""
    if isinstance(v, dict):
        return {str(k): clean_deep(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean_deep(x) for x in v]
    return clean(v)


@app.delete("/api/datasets/{dataset_id}", tags=["datasets"])
def delete_dataset(dataset_id: str):
    dataset_meta(dataset_id)
    shutil.rmtree(DATASETS / dataset_id)
    return {"deleted": dataset_id}


# =====================================================================
# Params
# =====================================================================
def default_params() -> dict:
    return yaml.safe_load(PARAMS_FILE.read_text())


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class TrainRequest(BaseModel):
    dataset_id: Optional[str] = Field(None, description="From POST /api/datasets. Overrides data.raw_path.")
    params: Optional[dict] = Field(None, description="Same structure as params.yaml (full or partial).")
    params_yaml: Optional[str] = Field(None, description="Alternative to `params`: the YAML text itself.")
    merge_defaults: bool = Field(True, description="Fill missing keys from the repo's params.yaml.")
    name: Optional[str] = Field(None, description="A label for this run.")
    lock_test: bool = Field(False, description="Hide the test (exam) scores until you call "
                                                "POST /api/jobs/{job_id}/unlock-test for the run you choose. "
                                                "Compare runs by their CV score meanwhile.")

    model_config = {"json_schema_extra": {"examples": [{
        "dataset_id": "ds_20261207_170000_ab12cd",
        "name": "churn - balanced",
        "params": {
            "base": {"task": "classification"},
            "data": {"target": "churn", "drop_columns": ["customer_id"]},
            "compare": {"models": ["lr", "rf", "lightgbm"], "sort_metric": "F1"},
            "tune": {"enabled": True, "n_iter": 20},
        }}]}}


DATA_DIRS = CONFIG["data_dirs"]
OUTSIDE = ("is outside the folders this server may read data from. Upload the file (New run, or POST /api/datasets) "
           "and use its dataset id instead, or ask the server's admin to add its folder to data_dirs in "
           "configuration.json")


def allowed_path(text, user: dict, what: str) -> Path:
    """A data file named in the settings, made absolute with symlinks and ../ resolved. Through the API it must lie
    in an uploaded dataset the user may see, or in one of data_dirs (configuration.json); admins may read other
    files only with allow_any_path_for_admins. The check comes BEFORE the file is opened, so the message never
    reveals anything about files outside (SEC-1). The CLI (ingest.py) is not restricted."""
    p = Path(str(text)).expanduser()
    p = (p if p.is_absolute() else CODE_ROOT / p).resolve()
    datasets = DATASETS.resolve()
    if p.is_relative_to(datasets):
        rel = p.relative_to(datasets).parts
        meta = read_json(datasets / rel[0] / "meta.json") if rel else None
        if not meta or not can_see(user, meta.get("owner")) or Path(meta["path"]).resolve() != p:
            raise HTTPException(422, f"{what}: uploaded file not found")   # same answer whether it exists or not
    elif not any(p.is_relative_to(d) for d in DATA_DIRS) and not (
            user["role"] == "admin" and CONFIG["allow_any_path_for_admins"]):
        raise HTTPException(422, f"{what}: '{text}' {OUTSIDE}")
    if not p.is_file():
        raise HTTPException(422, f"{what}: file not found: {text}. Upload it and use its dataset id")
    return p


def meta_columns(meta: dict) -> list:
    return [c["name"] for c in meta["columns"]]


def visible_dataset(dataset_id: str, user: dict) -> dict:
    """meta.json of an uploaded dataset the user may see; 404 otherwise (also for ids in a request body,
    which the URL middleware never sees)."""
    meta = read_json(DATASETS / str(dataset_id) / "meta.json") if re.fullmatch(r"ds_[\w-]+", str(dataset_id)) else None
    if not meta or not can_see(user, meta.get("owner")):
        raise HTTPException(404, f"dataset '{dataset_id}' not found")
    return meta


def resolve_joins(p: dict, user: dict) -> dict:
    """data.joins may name uploaded files by dataset id ("ds_..."): turn them into file paths, check the user may
    see them, and return the columns the joins will add as {column: known_in_advance} (so forecast / column checks
    know about them)."""
    from checks import normalize_joins
    added = {}
    for i, j in enumerate(normalize_joins(p["data"].get("joins")) or [], 1):
        if not isinstance(j, dict):
            continue
        ref = j.get("dataset_id") or (j.get("path") if str(j.get("path", "")).startswith("ds_") else None)
        if ref:
            try:
                meta = visible_dataset(ref, user)
            except HTTPException:
                raise HTTPException(422, f"data.joins #{i}: uploaded file '{ref}' not found") from None
            j.update(dataset_id=ref, path=meta["path"], label=meta.get("filename"))
            cols = [c["name"] for c in meta["columns"]]
        else:
            path = allowed_path(j.get("path", ""), user, f"data.joins #{i}")
            j["path"] = str(path)
            try:
                cols = list(pd.read_csv(path, nrows=0).columns)
            except Exception:
                raise HTTPException(422, f"data.joins #{i}: '{j['path']}' could not be read as a CSV file") from None
        on = [j["on"]] if isinstance(j.get("on"), str) else list(j.get("on") or [])
        known = j.get("known_in_advance") is True
        if j.get("duplicates") == "count":
            added[f"{j.get('prefix') or ''}count"] = known
        else:
            keep = j["columns"] if j.get("columns") is not None else [c for c in cols if c not in on]
            added.update({f"{j.get('prefix') or ''}{c}": known for c in keep})
        if j.get("indicator"):
            added[j["indicator"]] = known
    return added


def build_params(req: TrainRequest, who: dict = None) -> dict:
    if req.params and req.params_yaml:
        raise HTTPException(422, "send either `params` or `params_yaml`, not both")
    user = req.params or {}
    if req.params_yaml:
        try:
            user = yaml.safe_load(req.params_yaml) or {}
        except yaml.YAMLError as e:
            raise HTTPException(422, f"invalid YAML: {e}")
    if not isinstance(user, dict):
        raise HTTPException(422, "params must be a mapping / JSON object")
    p = deep_merge(default_params(), user) if req.merge_defaults else copy.deepcopy(user)
    for k in ("base", "data", "preprocess", "compare", "tune", "ensemble", "threshold", "reports", "forecast"):
        p.setdefault(k, {})
        if p[k] is None:
            p[k] = {}

    # The UI sends free-form extra PyCaret options under preprocess.extra
    extra = p["preprocess"].pop("extra", None) or {}
    if not isinstance(extra, dict):
        raise HTTPException(422, "preprocess.extra must be a JSON object")
    p["preprocess"].update(extra)

    who = who or LOCAL                        # the logged-in person (`user` below is their settings)
    joined = resolve_joins(p, who)
    if req.dataset_id:
        meta = visible_dataset(req.dataset_id, who)
        p["data"]["raw_path"] = meta["path"]
        cols = [c["name"] for c in meta["columns"]] + list(joined)
        target = p["data"].get("target")
        if target not in cols:
            raise HTTPException(422, f"target '{target}' is not a column of this dataset. Columns: {cols}")
        if target in (p["data"].get("drop_columns") or []):
            raise HTTPException(422, "the target column cannot also be in drop_columns")
        split = p["data"].get("split", "random")
        col = p["data"].get(f"{split}_column") if split in ("group", "time") else None
        if col and col not in cols:
            raise HTTPException(422, f"data.{split}_column '{col}' is not a column of this dataset")
        task = p["base"].get("task")
        if task in ("classification", "regression"):   # VAL-1: the file itself, before a job starts
            use = [c for c in {target, col if split == "group" else None} if c and c in meta_columns(meta)]
            if use:
                problems = config_errors(p) or data_errors(
                    pd.read_csv(meta["path"], usecols=use), target, task, group_column=col if split == "group" else None,
                    folds=int(p["compare"].get("fold", 5) or 5), test_size=float(p["data"].get("test_size", 0.2) or 0.2))
                if problems:
                    raise HTTPException(422, {"message": "invalid params", "errors": problems})
        if p["base"].get("task") == "forecast":
            fc = p["forecast"]
            idc = fc.get("id_column")
            used = [fc.get("time_column")] + ([idc] if isinstance(idc, str) else list(idc or [])) + list(fc.get("covariates") or [])
            bad = [c for c in used if c and c not in cols]
            if bad:
                raise HTTPException(422, f"forecast column(s) {bad} are not columns of this dataset")
            from forecasting import joined_roles, not_known_error
            bad, _ = joined_roles(list(fc.get("covariates") or []), joined)
            if bad:   # ML-6: a joined column is only "known in advance" when its join says so
                raise HTTPException(422, not_known_error(bad))
    else:
        p["data"]["raw_path"] = str(allowed_path(p["data"].get("raw_path", ""), who, "data.raw_path"))

    errors = config_errors(p)
    if errors:
        raise HTTPException(422, {"message": "invalid params", "errors": errors})
    return p


@app.get("/api/options", tags=["params"], summary="Every option with plain-English help (drives the UI form)")
def options():
    return all_options()


@app.get("/api/params/default", tags=["params"], summary="Default params (the repo's params.yaml) as JSON")
def params_default():
    return default_params()


@app.post("/api/params/validate", tags=["params"], summary="Check params without training")
def params_validate(req: TrainRequest, request: Request):
    p = build_params(req, user_of(request))
    return {"valid": True, "params": p, "yaml": yaml.safe_dump(p, sort_keys=False)}


@app.post("/api/params/to-yaml", tags=["params"], response_class=PlainTextResponse)
def params_to_yaml(params: dict = Body(...)):
    return yaml.safe_dump(params, sort_keys=False, allow_unicode=True)


@app.post("/api/params/from-yaml", tags=["params"], summary="Convert YAML text to a JSON dict")
def params_from_yaml(text: str = Body(..., media_type="text/plain")):
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise HTTPException(422, f"invalid YAML: {e}")
    if not isinstance(data, dict):
        raise HTTPException(422, "YAML must be a mapping")
    return data


# =====================================================================
# Jobs
# =====================================================================
class JobManager:
    """Runs jobs: claims them from the shared SQLite store (app/jobstore.py), one subprocess per stage.
    Safe with several uvicorn workers; jobs interrupted by a restart continue from the unfinished stage."""

    def __init__(self):
        if KEEP_DAYS:
            removed = cleanup(STORAGE, float(KEEP_DAYS))
            if removed:
                print(f"storage cleanup: removed {len(removed)} old item(s)", flush=True)
        self.store = JobStore(STORAGE / "automl.db", RUNS)
        self.worker = f"{socket.gethostname()}:{os.getpid()}"
        self.pool = ThreadPoolExecutor(max_workers=MAX_PARALLEL_JOBS)
        self.procs: dict = {}
        self.local: set = set()
        self.wake = threading.Event()
        threading.Thread(target=self._dispatch, daemon=True).start()

    def path(self, job_id: str) -> Path:
        return RUNS / job_id

    def get(self, job_id: str) -> dict:
        j = self.store.get(job_id)
        if not j:
            raise HTTPException(404, f"job '{job_id}' not found")
        return j

    def update(self, job_id: str, **kw):
        return self.store.update(job_id, **kw)

    def all(self) -> list:
        return self.store.all()

    def submit(self, params: dict, dataset_id: Optional[str], name: Optional[str], lock_test: bool = False,
               owner: Optional[str] = None, reproduces: Optional[str] = None) -> dict:
        job_id = new_id("job")
        run = self.path(job_id)
        run.mkdir(parents=True)
        (run / "params.yaml").write_text(yaml.safe_dump(params, sort_keys=False, allow_unicode=True))
        task = params["base"]["task"]
        job = {
            "job_id": job_id, "name": name or f"{params['data']['target']} ({task})",
            "status": "queued", "progress": 0, "stage": "queued", "message": "Waiting to start",
            "dataset_id": dataset_id, "task": task, "target": params["data"]["target"],
            "sort_metric": (params.get("forecast") or {}).get("metric", "MASE") if task == "forecast"
            else params["compare"].get("sort_metric"),
            "created_at": now(), "started_at": None, "finished_at": None, "error": None,
            "test_locked": lock_test, "owner": owner, "stages_done": [], "attempts": 0, "reproduces": reproduces,
        }
        self.store.put(job)
        self.wake.set()
        return job

    def _dispatch(self):
        """Every second (or when woken): requeue jobs of dead workers, then claim work if we have room."""
        while True:
            try:
                self.store.requeue_stale()
                while len(self.local) < MAX_PARALLEL_JOBS:
                    job = self.store.claim(self.worker, MAX_PARALLEL_JOBS)
                    if not job:
                        break
                    self.local.add(job["job_id"])
                    self.pool.submit(self._run, job["job_id"])
            except Exception as e:   # never let the dispatcher die (e.g. the storage folder was removed)
                print(f"job dispatcher: {e}", flush=True)
            self.wake.wait(1.0)
            self.wake.clear()

    def cancel(self, job_id: str) -> dict:
        j = self.get(job_id)
        if j["status"] not in ("queued", "running"):
            raise HTTPException(409, f"job is already {j['status']}")
        j = self.update(job_id, status="cancelled", message="Cancelled by user", finished_at=now())
        self._kill(job_id)   # if it runs in this process; other workers notice on their next heartbeat
        return j

    def _kill(self, job_id: str):
        pid = self.procs.get(job_id) or (self.store.get(job_id) or {}).get("proc_pid")
        if pid:
            try:   # kill the whole group: PyCaret / AutoGluon start worker processes too
                os.killpg(int(pid), signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                pass

    def _launch(self, run: Path, stage: str, env: dict) -> int:
        """Start a stage in its own process group, writing to log.txt (not a pipe) and its exit code to a file,
        so it keeps running if this server restarts, and a new server can adopt it."""
        exitf = run / f".exit_{stage}"
        exitf.unlink(missing_ok=True)
        script = CODE_ROOT / "src" / f"{stage}.py"
        cmd = f'"{sys.executable}" -u "{script}" >> "{run / "log.txt"}" 2>&1; echo $? > "{exitf}"'
        proc = subprocess.Popen(["/bin/sh", "-c", cmd], cwd=run, env=env, stdin=subprocess.DEVNULL,
                                start_new_session=True)
        threading.Thread(target=proc.wait, daemon=True).start()   # reap it when it ends (no zombie)
        return proc.pid

    def _watch(self, job_id: str, run: Path, stage: str, pid: int, offset: int):
        """Follow log.txt from `offset` (progress lines -> job state) until the stage's exit file appears."""
        exitf, last_lines, gone_since = run / f".exit_{stage}", [], None
        with open(run / "log.txt", "r", errors="replace") as f:
            f.seek(offset)
            while True:
                line = f.readline()
                if line:
                    if line.startswith("@@PROGRESS"):
                        _, pct, *msg = line.strip().split(" ", 2)
                        self.update(job_id, progress=int(pct), message=" ".join(msg))
                    elif line.strip():
                        last_lines = (last_lines + [line.rstrip()])[-15:]
                    continue
                if exitf.exists() and exitf.read_text().strip():
                    for line in f:   # whatever was written last
                        if line.strip() and not line.startswith("@@PROGRESS"):
                            last_lines = (last_lines + [line.rstrip()])[-15:]
                    return int(exitf.read_text().strip()), last_lines
                if not worker_alive(f"{socket.gethostname()}:{pid}"):
                    gone_since = gone_since or time.time()
                    if time.time() - gone_since > 3:   # killed without writing an exit code
                        return -9, last_lines
                time.sleep(0.3)

    def _heartbeat(self, job_id: str, stop: threading.Event):
        while not stop.wait(5):
            if self.store.beat(job_id, self.worker) in ("cancelled", "deleted"):
                self._kill(job_id)

    def _run(self, job_id: str):
        run = self.path(job_id)
        log = open(run / "log.txt", "a", buffering=1)
        job = self.get(job_id)
        done = list(job.get("stages_done") or [])
        adopt = job.get("adopt")   # {stage, pid}: still running from before the restart: watch it, don't restart it
        if adopt:
            log.write(f"\n===== SERVER RESTARTED: the '{adopt['stage']}' stage kept running and is followed again =====\n")
            self.update(job_id, adopt=None)
        elif job.get("resumed"):
            log.write(f"\n===== RESUMED after a server restart; finished stages kept: {done or 'none'} =====\n")
        self.update(job_id, started_at=job.get("started_at") or now(), message="Starting")
        env = {**os.environ, "PIPELINE_RUN_DIR": str(run), "PYTHONUNBUFFERED": "1",
               "PYTHONWARNINGS": "ignore", "AUTOML_JOB_ID": job_id}
        stop = threading.Event()
        threading.Thread(target=self._heartbeat, args=(job_id, stop), daemon=True).start()
        try:
            for stage in STAGES:
                if stage in done:
                    continue
                if adopt and adopt["stage"] == stage:
                    pid, offset = int(adopt["pid"]), (run / "log.txt").stat().st_size
                    adopt = None
                else:
                    self.update(job_id, stage=stage)
                    log.write(f"\n===== STAGE: {stage} =====\n")
                    log.flush()
                    offset = (run / "log.txt").stat().st_size
                    pid = self._launch(run, stage, env)
                self.procs[job_id] = pid
                self.update(job_id, proc_pid=pid)
                code, last_lines = self._watch(job_id, run, stage, pid, offset)
                if self.store.get(job_id).get("status") == "cancelled":
                    log.write("\nCancelled by user.\n")
                    return
                if code != 0:
                    err = next((ln for ln in reversed(last_lines) if "CONFIG ERROR" in ln or "Error" in ln),
                               last_lines[-1] if last_lines else f"{stage} failed")
                    block = "\n".join(last_lines[-6:])
                    self.update(job_id, status="failed", error=err, error_detail=block,
                                message=f"Failed during {stage}", finished_at=now(), worker=None)
                    return
                done.append(stage)
                self.update(job_id, stages_done=done, proc_pid=None)
            self.update(job_id, status="completed", progress=100, stage="done",
                        message="Finished", finished_at=now(), worker=None)
        except Exception as e:  # unexpected server-side problem
            self.update(job_id, status="failed", error=str(e), finished_at=now(), worker=None)
        finally:
            stop.set()
            self.procs.pop(job_id, None)
            self.local.discard(job_id)
            log.close()
            self.wake.set()


jobs = JobManager()


def model_ready(run: Path) -> bool:
    """A PyCaret model (model.pkl) or an AutoGluon forecaster (forecast task)."""
    return (run / "models/model.pkl").exists() or (run / "models/forecaster/predictor.pkl").exists()


def cv_score(summary: dict, metric: str):
    """The run's final cross-validation score (training rows only): after ensemble, else tune, else compare."""
    stages = (summary or {}).get("stages") or {}
    last = next((stages[s] for s in ("ensemble", "tune", "compare") if stages.get(s)), {})
    return last.get(metric)


# Exam lock (ISSUES ML-1): picking the run with the best TEST score quietly turns the test set into
# training data. Locked runs hide everything computed on the test rows until the user picks a final run.
# Every summary key computed from the test rows. New runs also list theirs in summary["exam_keys"] (written by
# evaluate), so a key added later is hidden even if this list is forgotten; the list covers older runs.
TEST_ONLY_SUMMARY_KEYS = ("test_ci", "test_scores_at_50pct", "fairness", "test_drift", "test_class_counts",
                          "positive_rate", "majority_baseline_accuracy", "baseline_mae", "exam_warnings",
                          "exam_small")


def hide_exam(summary: Optional[dict]) -> Optional[dict]:
    if not summary:
        return summary
    hidden = set(TEST_ONLY_SUMMARY_KEYS) | set(summary.get("exam_keys") or [])
    return {k: v for k, v in summary.items() if k not in hidden}


def is_locked(job_id: str) -> bool:
    return bool((jobs.store.get(job_id) or {}).get("test_locked"))


def exam_views(dataset_id: Optional[str]) -> Optional[int]:
    """How many finished runs on this dataset show their exam score (each look is a chance to over-fit it)."""
    if not dataset_id:
        return None
    return sum(1 for j in jobs.all() if j.get("dataset_id") == dataset_id and j.get("status") == "completed"
               and not j.get("test_locked"))


def read_results(job_id: str) -> dict:
    run = jobs.path(job_id)
    job = jobs.store.get(job_id) or read_json(run / "job.json", {})
    locked = bool(job.get("test_locked"))
    rep = run / "reports"
    lb = None
    if (rep / "model_comparison.csv").exists():
        try:
            df = pd.read_csv(rep / "model_comparison.csv")
            lb = json.loads(df.to_json(orient="records"))
        except Exception:
            lb = None
    preds = None
    if (rep / "test_predictions.csv").exists():
        preds = json.loads(pd.read_csv(rep / "test_predictions.csv").head(50).to_json(orient="records"))
    # charts drawn from the exam rows (forecast: what happened vs the forecast) live in exam_plots/
    plots = sorted(p.name for d in (["plots"] if locked else ["plots", "exam_plots"]) for p in (rep / d).glob("*.png"))
    summary = read_json(rep / "summary.json")
    if locked:
        summary = hide_exam(summary)
    return {
        "test_locked": locked,
        "exam_views": exam_views(job.get("dataset_id")),
        "manifest": read_json(rep / "manifest.json"),
        "reproduction": reproduction(job) if job.get("status") == "completed" else None,
        "cv_score": cv_score(summary, job.get("sort_metric")),
        "test_scores": None if locked else read_json(rep / "metrics.json"),
        "leaderboard": lb,
        "summary": summary,
        "best_model": read_json(rep / "best_model.json"),
        "test_predictions_sample": None if locked else preds,
        "plots": [{"name": p.rsplit(".", 1)[0], "url": f"/api/jobs/{job_id}/plots/{p}"} for p in plots],
        "model_url": f"/api/jobs/{job_id}/model" if (run / "models/model.pkl").exists() else None,
        "bundle_url": f"/api/jobs/{job_id}/bundle" if model_ready(run) else None,
        "params_url": f"/api/jobs/{job_id}/params",
    }


@app.post("/api/train", tags=["jobs"], summary="Start training in the background", status_code=202)
def train(req: TrainRequest, request: Request):
    """
    Send the same structure as params.yaml, as JSON (`params`) or as YAML text (`params_yaml`).
    Partial params are filled from the repo's params.yaml unless `merge_defaults` is false.
    Returns immediately with a job_id; poll `GET /api/jobs/{job_id}` for progress.
    """
    p = build_params(req, user_of(request))
    job = jobs.submit(p, req.dataset_id, req.name, lock_test=req.lock_test, owner=user_of(request)["name"])
    return {**job, "status_url": f"/api/jobs/{job['job_id']}",
            "results_url": f"/api/jobs/{job['job_id']}/results",
            "logs_url": f"/api/jobs/{job['job_id']}/logs"}


@app.get("/api/jobs", tags=["jobs"], summary="List all jobs, newest first")
def list_jobs(request: Request, limit: int = 50):
    user = user_of(request)
    out = [j for j in jobs.all() if can_see(user, j.get("owner"))]
    out.sort(key=lambda j: j.get("created_at") or "", reverse=True)
    for j in out[:limit]:
        rep = RUNS / j["job_id"] / "reports"
        j["test_scores"] = None if j.get("test_locked") else read_json(rep / "metrics.json")
        j["cv_score"] = cv_score(read_json(rep / "summary.json"), j.get("sort_metric"))
    return out[:limit]


@app.post("/api/jobs/{job_id}/reproduce", tags=["jobs"], status_code=202,
          summary="Run a finished job again with exactly the same data and settings, and check the scores match")
def reproduce(job_id: str, request: Request):
    j = jobs.get(job_id)
    if j["status"] != "completed":
        raise HTTPException(409, "only completed runs can be reproduced")
    params = yaml.safe_load((jobs.path(job_id) / "params.yaml").read_text())
    if not Path(params["data"]["raw_path"]).exists():
        raise HTTPException(409, "the original data file is gone (deleted or cleaned up)")
    new = jobs.submit(params, j.get("dataset_id"), f"Reproduce: {j.get('name')}", lock_test=bool(j.get("test_locked")),
                      owner=user_of(request)["name"], reproduces=job_id)
    return {**new, "status_url": f"/api/jobs/{new['job_id']}"}


def reproduction(job: dict) -> Optional[dict]:
    """For a 'reproduce' run: same data / code / versions as the original, and do the scores match?"""
    orig = job.get("reproduces")
    if not orig:
        return None
    a, b = (read_json(RUNS / i / "reports/manifest.json") or {} for i in (orig, job["job_id"]))
    ma, mb = (read_json(RUNS / i / "reports/metrics.json") or {} for i in (orig, job["job_id"]))
    diffs = {k: round(float(mb[k]) - float(ma[k]), 6) for k in ma if k in mb and abs(float(mb[k]) - float(ma[k])) > 1e-9}
    if is_locked(orig) or job.get("test_locked"):   # the differences are exam numbers too
        diffs = {k: "hidden (exam locked)" for k in diffs}
    return {"of": orig, "same_data": a.get("data", {}).get("sha256") == b.get("data", {}).get("sha256"),
            "same_code": a.get("code_sha256") == b.get("code_sha256"),
            "same_versions": a.get("versions") == b.get("versions"),
            "scores_match": not diffs if ma and mb else None, "differences": diffs}


@app.post("/api/jobs/{job_id}/unlock-test", tags=["jobs"],
          summary="Show the exam (test) scores of a locked run: do this once, for the run you chose")
def unlock_test(job_id: str):
    j = jobs.get(job_id)
    if j["status"] != "completed":
        raise HTTPException(409, "the job must be completed")
    return jobs.update(job_id, test_locked=False, test_unlocked_at=now())


@app.get("/api/jobs/{job_id}", tags=["jobs"], summary="Live status, progress, leaderboard so far")
def get_job(job_id: str):
    j = jobs.get(job_id)
    j["results"] = read_results(job_id)
    return j


@app.get("/api/jobs/{job_id}/logs", tags=["jobs"], response_class=PlainTextResponse,
         summary="Log text; use offset to fetch only new lines")
def get_logs(job_id: str, offset: int = Query(0, ge=0)):
    jobs.get(job_id)
    f = jobs.path(job_id) / "log.txt"
    if not f.exists():
        return PlainTextResponse("", headers={"X-Next-Offset": "0"})
    data = f.read_bytes()
    chunk = data[offset:].decode("utf-8", errors="replace")
    # progress lines are for the progress bar, not for people
    chunk = "".join(ln for ln in chunk.splitlines(keepends=True) if not ln.startswith("@@PROGRESS"))
    return PlainTextResponse(chunk, headers={"X-Next-Offset": str(len(data))})


@app.get("/api/jobs/{job_id}/results", tags=["jobs"], summary="Final scores, leaderboard, best model, plots")
def get_results(job_id: str):
    j = jobs.get(job_id)
    return {"job_id": job_id, "status": j["status"], **read_results(job_id)}


@app.get("/api/jobs/{job_id}/params", tags=["jobs"], response_class=PlainTextResponse,
         summary="The exact params.yaml this job used")
def get_job_params(job_id: str):
    jobs.get(job_id)
    return (jobs.path(job_id) / "params.yaml").read_text()


@app.get("/api/jobs/{job_id}/plots/{filename}", tags=["jobs"])
def get_plot(job_id: str, filename: str):
    run = jobs.path(job_id).resolve()
    dirs = ["plots"] if is_locked(job_id) else ["plots", "exam_plots"]   # exam charts only after unlock
    for d in dirs:
        f = (run / "reports" / d / filename).resolve()
        if f.is_relative_to(run / "reports" / d) and f.is_file():
            return FileResponse(f, media_type="image/png")
    raise HTTPException(404, "plot not found")


@app.get("/api/jobs/{job_id}/exam-log", tags=["jobs"], response_class=PlainTextResponse,
         summary="The final exam's detailed output (per-class report, fairness lines); after unlock only")
def get_exam_log(job_id: str):
    jobs.get(job_id)
    if is_locked(job_id):
        raise HTTPException(409, "the exam score of this run is hidden; reveal it first (unlock-test)")
    f = jobs.path(job_id) / "reports/exam_log.txt"
    return f.read_text() if f.exists() else ""


@app.get("/api/jobs/{job_id}/model", tags=["jobs"], summary="Download the trained model (.pkl)")
def download_model(job_id: str):
    f = jobs.path(job_id) / "models/model.pkl"
    if not f.exists():
        raise HTTPException(404, "model not ready")
    return FileResponse(f, filename=f"{job_id}_model.pkl", media_type="application/octet-stream")


BUNDLE_README = """How to use this model outside the app
=====================================

Files
  model.pkl     the trained pipeline (cleaning steps + model)
  schema.json   the columns it expects, their normal values, and the yes/no cut-off
  params.yaml   the exact settings it was trained with

Needs Python 3.11 and the same library versions as the app (pycaret==3.3.2, scikit-learn==1.4.2,
numpy==1.26.4, pandas==2.1.4). Other versions may fail to load the file.

    import json
    import pandas as pd
    from pycaret.{task} import load_model, predict_model

    model = load_model("model")              # without the .pkl
    schema = json.load(open("schema.json"))
    df = pd.read_csv("new_rows.csv")
    df = df[[c["name"] for c in schema["features"]]]   # same columns, same order
    {predict_line}
    print(out[["prediction_label"]])

{cutoff_note}
"""


@app.get("/api/jobs/{job_id}/bundle", tags=["jobs"],
         summary="Download the model + its schema (columns, yes/no cut-off) + params as one .zip")
def download_bundle(job_id: str):
    """The .pkl alone always predicts at a 50% cut-off. This zip also carries schema.json, which has
    the cut-off chosen during training, and a README with the exact code to apply it."""
    run = jobs.path(job_id)
    model = run / "models/model.pkl"
    if not model_ready(run):
        raise HTTPException(404, "model not ready")
    schema = read_json(run / "models/schema.json") or {}
    if schema.get("task") == "forecast":
        return forecast_bundle(job_id, run, schema)
    thr = schema.get("threshold")
    task = schema.get("task") or jobs.get(job_id).get("task", "classification")
    readme = BUNDLE_README.format(
        task=task,
        predict_line=("out = predict_model(model, data=df, probability_threshold=schema[\"threshold\"])"
                      if thr is not None else "out = predict_model(model, data=df)"),
        cutoff_note=(f"Yes/no cut-off: {thr}. The model says \"{schema.get('positive_label')}\" when its chance "
                     f"is at least {thr:.0%}. Loading model.pkl without probability_threshold uses 50% instead."
                     if thr is not None else ""))
    out = run / "models/bundle.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(model, "model.pkl")
        for src, name in ((run / "models/schema.json", "schema.json"), (run / "params.yaml", "params.yaml")):
            if src.exists():
                z.write(src, name)
        z.writestr("README.txt", readme)
    return FileResponse(out, filename=f"{job_id}_model.zip", media_type="application/zip")


FORECAST_README = """How to use this forecaster outside the app
==========================================

Files
  forecaster/   the AutoGluon TimeSeriesPredictor (all models of the race, the winner is the default)
  schema.json   target, date column, series column, covariates, frequency ({freq}) and horizon ({horizon})
  params.yaml   the exact settings it was trained with
  forecast_models.py   needed only if TimesFM 3 is part of it (keep it next to your script)

Needs Python 3.11 and: pip install "autogluon.timeseries==1.6.*" "timesfm[torch]>=3.0"

    import pandas as pd
    from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor

    history = pd.read_csv("history.csv")          # columns: item_id, timestamp, {target}{covs}
    data = TimeSeriesDataFrame.from_data_frame(history, id_column="item_id", timestamp_column="timestamp")
    predictor = TimeSeriesPredictor.load("forecaster")
    forecast = predictor.predict(data{known})        # columns: mean, 0.1 ... 0.9
    print(forecast[["mean", "0.1", "0.9"]])        # 0.1 to 0.9 = the 80% range

Rename your columns to item_id / timestamp first (one series: item_id can be any constant).
"""


def forecast_bundle(job_id: str, run: Path, schema: dict):
    covs = schema.get("covariates") or []
    readme = FORECAST_README.format(
        freq=schema.get("freq"), horizon=schema.get("horizon"), target=schema.get("target"),
        covs=", " + ", ".join(covs) if covs else "",
        known=", known_covariates=future_rows" if covs else "")
    out = run / "models/bundle.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in (run / "models/forecaster").rglob("*"):
            if f.is_file():
                z.write(f, Path("forecaster") / f.relative_to(run / "models/forecaster"))
        for src, name in ((run / "models/schema.json", "schema.json"), (run / "params.yaml", "params.yaml"),
                          (CODE_ROOT / "src/forecast_models.py", "forecast_models.py")):
            if src.exists():
                z.write(src, name)
        z.writestr("README.txt", readme)
    return FileResponse(out, filename=f"{job_id}_forecaster.zip", media_type="application/zip")


@app.post("/api/jobs/{job_id}/cancel", tags=["jobs"])
def cancel_job(job_id: str):
    return jobs.cancel(job_id)


@app.delete("/api/jobs/{job_id}", tags=["jobs"])
def delete_job(job_id: str):
    j = jobs.get(job_id)
    if j["status"] in ("queued", "running"):
        raise HTTPException(409, "cancel the job first")
    if REGISTRY.names_using(job_id):
        raise HTTPException(409, f"this run is in use as {REGISTRY.names_using(job_id)}; put another version "
                                 "in use or retire it first")
    shutil.rmtree(jobs.path(job_id))
    jobs.store.delete(job_id)
    MODELS.drop(job_id)
    return {"deleted": job_id}


@app.post("/api/jobs/{job_id}/predict", tags=["jobs"], summary="Predict new rows with a finished job's model")
async def predict(job_id: str, file: UploadFile = File(...),
                  format: str = Query("json", pattern="^(json|csv)$"),
                  explain: bool = Query(False, description="add reason_1..3 (why this prediction) for up to 2000 rows"),
                  sheet: Optional[str] = Query(None, description="Excel worksheet name; defaults to the first sheet")):
    j = jobs.get(job_id)
    run = jobs.path(job_id)
    if j["status"] != "completed" or not model_ready(run):
        raise HTTPException(409, "model not ready - the job must be completed")
    pid = uuid.uuid4().hex[:8]
    pred_dir = run / "predictions"
    pred_dir.mkdir(exist_ok=True)
    inp, out = pred_dir / f"{pid}_input.csv", pred_dir / f"{pid}_predictions.csv"
    await save_table_upload(file, inp, sheet)
    env = {**os.environ, "PIPELINE_RUN_DIR": str(run), "PYTHONWARNINGS": "ignore"}
    # predict.py loads the model (seconds): wait for it in a worker thread so the server keeps answering (REL-2)
    res = await run_in_threadpool(subprocess.run, [sys.executable, str(CODE_ROOT / "src/predict.py"), "--input",
                                                   str(inp), "--output", str(out)] + (["--explain"] if explain else []),
                                  cwd=run, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        msg = (res.stderr or res.stdout).strip().splitlines()[-1]
        raise HTTPException(400, f"prediction failed: {msg.removeprefix('ERROR: ')}")
    if format == "csv":
        return FileResponse(out, filename="predictions.csv", media_type="text/csv")
    df = await run_in_threadpool(pd.read_csv, out)
    # predict.py prints column notes and drift warnings as "note: ..." lines
    notes = [ln.removeprefix("note: ") for ln in res.stdout.splitlines() if ln.startswith("note: ")]
    method = next((ln.split(": ", 1)[1] for ln in res.stdout.splitlines() if ln.startswith("reason_method: ")), None)
    return {"rows": len(df), "download_url": f"/api/jobs/{job_id}/predictions/{out.name}", "notes": notes,
            "reason_method": method,
            "predictions": json.loads(df.head(500).to_json(orient="records"))}


class RowsRequest(BaseModel):
    rows: list[dict] = Field(..., min_length=1, max_length=10000,
                             description="One object per row: {column: value}. The target is not needed.")
    explain: bool = Field(False, description="Also return the top 3 reasons per row (slower: each row is "
                                             "re-predicted a few hundred times). Up to 500 rows.")
    explain_method: str = Field("auto", pattern="^(auto|shap|swap)$",
                                description="auto = exact SHAP for tree models if installed, else column swap")

    model_config = {"json_schema_extra": {"examples": [{"rows": [
        {"Pclass": 3, "Sex": "male", "Age": 22, "SibSp": 1, "Parch": 0, "Fare": 7.25, "Embarked": "S"}]}]}}


MODELS = ModelCache(RUNS, size=CONFIG["model_cache_size"])
REGISTRY = Registry(STORAGE / "automl.db", RUNS)


def finished_model(job_id: str) -> dict:
    j = jobs.get(job_id)
    if j["status"] != "completed" or not (jobs.path(job_id) / "models/model.pkl").exists():
        raise HTTPException(409, "model not ready - the job must be completed")
    return j


@app.post("/api/jobs/{job_id}/predict-rows", tags=["jobs"],
          summary="Real-time prediction for a few rows sent as JSON (no file upload)")
def predict_rows(job_id: str, req: RowsRequest):
    """The model stays loaded after the first call, so later calls answer in milliseconds.
    Columns are checked against the training columns first."""
    if jobs.get(job_id).get("task") == "forecast":
        raise HTTPException(422, "forecasts need the whole history: upload it to POST /api/jobs/{job_id}/predict")
    j = finished_model(job_id)
    try:
        out, notes, schema = MODELS.predict(job_id, j["task"], j["target"], req.rows, req.explain, req.explain_method)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception:   # REL-1: logged with its traceback (uvicorn's own log is silenced once PyCaret loads)
        log_unexpected(STORAGE / "logs/server.log", "predict-rows")
        raise HTTPException(500, "prediction hit an unexpected problem (details are in storage/logs/server.log). "
                                 "Please try again") from None
    return rows_response(out, notes, schema, req.explain, clean_deep)


# =====================================================================
# Models in use: registry, stable prediction URL, feedback, monitoring (ISSUES E-4)
# =====================================================================
class PromoteRequest(BaseModel):
    job_id: str = Field(..., description="A completed run")
    note: Optional[str] = Field(None, description="Why this version, e.g. 'retrained on March data'")


NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,48}$")


@app.get("/api/registry", tags=["models in use"], summary="Every named model, the version in use and its history")
def registry_list():
    return REGISTRY.all()


@app.post("/api/registry/{name}/promote", tags=["models in use"],
          summary="Put a finished run in use under a stable name (the previous version is archived)")
def registry_promote(name: str, req: PromoteRequest, request: Request):
    if not NAME.match(name):
        raise HTTPException(422, "name: lowercase letters, digits, - and _ (e.g. churn or house-prices)")
    j = finished_model(req.job_id)
    user = user_of(request)
    if not can_change(user, j.get("owner")):
        raise HTTPException(403, "you can only put your own runs in use")
    if j.get("test_locked"):
        raise HTTPException(409, "reveal this run's exam score first (it is still locked)")
    try:
        return REGISTRY.promote(name, req.job_id, user["name"], req.note, admin=user["role"] == "admin")
    except PermissionError as e:
        raise HTTPException(403, f"the name '{name}' belongs to {e.args[0]}, who put it in use first. "
                                 "Choose another name, or ask them (or an admin) to put your run in use") from None


def name_owner_only(name: str, user: dict, action: str):
    """Only the owner of a model name (the first person who put it in use) or an admin may change it (SEC-2)."""
    owner = REGISTRY.owner(name)
    if owner is not None and user["role"] != "admin" and owner != user["name"]:
        raise HTTPException(403, f"only {owner} (who put '{name}' in use) or an admin can {action}")


@app.post("/api/registry/{name}/retire", tags=["models in use"], summary="Stop using a named model")
def registry_retire(name: str, request: Request):
    name_owner_only(name, user_of(request), "stop using it")
    if not REGISTRY.retire(name):
        raise HTTPException(404, f"no model in use called '{name}'")
    return {"retired": name}


def in_use(name: str) -> tuple:
    prod = REGISTRY.production(name)
    if not prod:
        raise HTTPException(404, f"no model in use called '{name}'. See GET /api/registry")
    return prod, jobs.get(prod["job_id"])


@app.post("/api/models/{name}/predict-rows", tags=["models in use"],
          summary="Predict with the model currently in use under this name (stable URL for your apps)")
def model_predict_rows(name: str, req: RowsRequest):
    """Same as the run's predict-rows, plus: every row gets a `prediction_id`. Send the real outcome later
    to /feedback with that id, and /monitor shows how the model does in real life."""
    prod, j = in_use(name)
    try:
        out, notes, schema = MODELS.predict(prod["job_id"], j["task"], j["target"], req.rows, req.explain,
                                            req.explain_method)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception:   # REL-1: logged with its traceback (uvicorn's own log is silenced once PyCaret loads)
        log_unexpected(STORAGE / "logs/server.log", "predict-rows")
        raise HTTPException(500, "prediction hit an unexpected problem (details are in storage/logs/server.log). "
                                 "Please try again") from None
    res = rows_response(out, notes, schema, req.explain, clean_deep)
    ids = REGISTRY.log(name, prod["job_id"], req.rows, out, drift_flags(out))
    for p, i in zip(res["predictions"], ids):
        p["prediction_id"] = i
    return {**res, "model": name, "version": prod["version"], "job_id": prod["job_id"]}


class FeedbackRequest(BaseModel):
    outcomes: list[dict] = Field(..., min_length=1, max_length=10000,
                                 description='[{"prediction_id": "...", "actual": "yes"}, ...]')


@app.post("/api/registry/{name}/feedback-key", tags=["models in use"],
          summary="Create (or replace) the key an app uses to send outcomes for this name; shown once")
def feedback_key_create(name: str, request: Request):
    if not REGISTRY.owner(name):
        raise HTTPException(404, f"no model called '{name}'. See GET /api/registry")
    name_owner_only(name, user_of(request), "create its feedback key")
    key = REGISTRY.new_feedback_key(name, user_of(request)["name"])
    return {"name": name, "feedback_key": key,
            "note": "Shown only now. Send it as the X-Feedback-Key header with POST /api/models/{name}/feedback."}


@app.delete("/api/registry/{name}/feedback-key", tags=["models in use"], summary="Revoke the feedback key")
def feedback_key_revoke(name: str, request: Request):
    name_owner_only(name, user_of(request), "revoke its feedback key")
    if not REGISTRY.revoke_feedback_key(name):
        raise HTTPException(404, f"'{name}' has no feedback key")
    return {"revoked": name}


@app.post("/api/models/{name}/feedback", tags=["models in use"],
          summary="Send the real outcomes of earlier predictions (what really happened)")
def model_feedback(name: str, req: FeedbackRequest, request: Request):
    """Accepted from the name's owner, an admin, or anyone sending the name's key in X-Feedback-Key
    (fake outcomes would make the live-quality numbers lie)."""
    user = user_of(request)
    key = request.headers.get("x-feedback-key")
    if key:
        if not REGISTRY.feedback_key_ok(name, key):
            raise HTTPException(403, "wrong or revoked feedback key")
    else:
        owner = REGISTRY.owner(name)
        if user["role"] != "admin" and owner != user["name"]:
            raise HTTPException(403, f"only {owner or 'the owner'} (who put '{name}' in use), an admin, or an app "
                                     "with the model's feedback key (X-Feedback-Key header) can send outcomes")
    bad = [o for o in req.outcomes if "prediction_id" not in o or "actual" not in o]
    if bad:
        raise HTTPException(422, "each outcome needs prediction_id and actual")
    n = REGISTRY.feedback(name, req.outcomes)
    return {"updated": n, "not_found": len(req.outcomes) - n}


@app.get("/api/models/{name}/monitor", tags=["models in use"],
         summary="Live use: predictions per day, confidence, drift, and real-life quality vs the exam")
def model_monitor(name: str, days: int = Query(30, ge=1, le=365)):
    prod, j = in_use(name)
    sm = read_json(jobs.path(prod["job_id"]) / "reports/summary.json") or {}
    locked = is_locked(prod["job_id"])   # can't normally happen (promote needs unlock), but never leak the exam
    report = monitor_report(REGISTRY.monitor(name, days), j["task"], read_json(jobs.path(prod["job_id"]) / "models/schema.json"),
                            None if locked else read_json(jobs.path(prod["job_id"]) / "reports/metrics.json"),
                            None if locked else sm.get("test_ci"))
    return clean_deep({"model": name, "in_use": prod, "days": days, **report})


@app.get("/api/compare", tags=["jobs"], summary="Side-by-side comparison of several runs")
def compare_jobs(ids: str = Query(..., description="Comma-separated job ids")):
    """Test scores, CV scores, confidence ranges, cut-off and every setting that differs."""
    job_ids = [i for i in ids.split(",") if i][:8]
    runs, flat = [], {}
    for jid in job_ids:
        j = jobs.get(jid)
        params = yaml.safe_load((jobs.path(jid) / "params.yaml").read_text()) or {}
        res = read_results(jid)
        sm = res["summary"] or {}
        runs.append({"job_id": jid, "name": j.get("name"), "status": j["status"], "task": j["task"],
                     "target": j["target"], "sort_metric": j.get("sort_metric"),
                     "created_at": j.get("created_at"),
                     "winner": (sm.get("winner") or {}).get("name"), "final_model": sm.get("final_model"),
                     "cv_score": res["cv_score"], "test_scores": res["test_scores"], "test_locked": res["test_locked"],
                     "test_ci": sm.get("test_ci"), "threshold": sm.get("threshold_used"),
                     "train_seconds": sm.get("train_seconds"),
                     "suspicious_columns": (sm.get("data_checks") or {}).get("suspicious_columns")})
        flat[jid] = flatten(params)
    # best CV score first (the test score is the final check, not the thing to choose by)
    metrics_ = {r["sort_metric"] for r in runs}
    if len(metrics_) == 1:
        m = metrics_.pop()
        runs.sort(key=lambda r: (r["cv_score"] is None,
                                 (r["cv_score"] or 0) * (1 if m in LOWER_IS_BETTER else -1)))
        job_ids = [r["job_id"] for r in runs]
    keys = sorted(set().union(*flat.values())) if flat else []
    diffs = {k: {jid: flat[jid].get(k) for jid in job_ids}
             for k in keys if k != "data.raw_path"
             and len({json.dumps(flat[jid].get(k), sort_keys=True, default=str) for jid in job_ids}) > 1}
    return {"runs": runs, "settings_that_differ": diffs}


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


@app.get("/api/jobs/{job_id}/schema", tags=["jobs"], summary="Columns, types and yes/no cut-off the model expects")
def get_schema(job_id: str):
    jobs.get(job_id)
    s = read_json(jobs.path(job_id) / "models/schema.json")
    if not s:
        raise HTTPException(404, "no schema (model not ready, or trained by an older version)")
    return s


@app.get("/api/jobs/{job_id}/predictions/{filename}", tags=["jobs"])
def get_prediction_file(job_id: str, filename: str):
    f = (jobs.path(job_id) / "predictions" / filename).resolve()
    if not f.is_relative_to(jobs.path(job_id).resolve()) or not f.exists():
        raise HTTPException(404, "file not found")
    return FileResponse(f, filename="predictions.csv", media_type="text/csv")


@app.get("/api/help", tags=["system"], response_class=PlainTextResponse,
         summary="The beginner's guide (docs/HELP.md, Markdown); the UI's Help page shows it")
def help_text():
    return (CODE_ROOT / "docs/HELP.md").read_text()


@app.get("/api/health", tags=["system"])
def health():
    return {"ok": True, "max_parallel_jobs": MAX_PARALLEL_JOBS, "auth_required": USERS.enabled,
            "max_upload_mb": MAX_UPLOAD_MB,
            # the UI shows a banner: login off, and other computers are allowed in
            "insecure_network": INSECURE_NETWORK and not USERS.enabled,
            # in a container that opt-in is normal (the server must listen on 0.0.0.0): the banner then says
            # what makes it safe (publishing the port on 127.0.0.1), as the server can't see how it was published
            "container": Path("/.dockerenv").exists()}


@app.post("/api/storage/cleanup", tags=["system"], summary="Delete finished runs / unused datasets older than N days")
def storage_cleanup(days: float = Query(..., gt=0), dry_run: bool = True):
    return {"dry_run": dry_run, "removed": cleanup(STORAGE, days, dry_run=dry_run)}


# =====================================================================
# UI
# =====================================================================
STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index():
    # ?v=<last change> on the scripts/styles, so browsers never keep an old copy after an update
    v = int(max(p.stat().st_mtime for p in STATIC.rglob("*") if p.suffix in (".js", ".css")))
    html = (STATIC / "index.html").read_text()
    return html.replace('.js"></script>', f'.js?v={v}"></script>').replace('style.css"', f'style.css?v={v}"')
