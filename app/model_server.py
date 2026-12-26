"""
Separate prediction server for models in use (ISSUES E-8): no training, no UI, just fast predictions.

    uv run python -m app.serve --model-server --workers 4

Each worker process loads the models it needs once (up to 5) with one lock per model, so 4 workers
answer up to 4 requests at the same time. It reads the same storage folder as the main server
(storage_dir in configuration.json) and logs every prediction there, so feedback and monitoring on the main server
see them. Same tokens as the main server (users file / api_token); viewers may predict.

    POST /predict/{name}   {"rows": [{...}], "explain": false}   -> predictions + prediction_id per row
    GET  /health
"""
import os
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT / "src"))
from app.jobstore import JobStore  # noqa: E402
from app.serve import is_local, same_origin  # noqa: E402
from app.serving import ModelCache, Registry, drift_flags, rows_response  # noqa: E402
from app.serving import log_unexpected as serving_log_unexpected  # noqa: E402
from app.users import Users  # noqa: E402
import settings  # noqa: E402

try:
    CONFIG = settings.load()
except settings.SettingsError as e:
    raise SystemExit(f"Settings problem: {e}")
STORAGE = CONFIG["storage_dir"]
# PyCaret writes logs.log into the current folder when a model is loaded in this process: keep it in storage/
os.environ.setdefault("PYCARET_CUSTOM_LOGGING_PATH", str(STORAGE / "pycaret.log"))
RUNS = STORAGE / "runs"
USERS = Users(CONFIG["users_file"], CONFIG["api_token"])
REGISTRY = Registry(STORAGE / "automl.db", RUNS)
JOBS = JobStore(STORAGE / "automl.db", RUNS)
MODELS = ModelCache(RUNS, size=CONFIG["model_cache_size"])

app = FastAPI(title="Auto ML model server", description="Predictions for models in use (see GET /api/registry "
                                                        "on the main server).", version=settings.version())


@app.middleware("http")
async def require_user(request: Request, call_next):
    # without login only this computer may connect, unless insecure_network is set (SEC-3, as the main server)
    if not USERS.enabled and not CONFIG["insecure_network"] and not is_local(request.client.host if request.client else ""):
        return JSONResponse({"detail": "This server has no login, so it only answers this computer. Switch login "
                                       "on, or set insecure_network: true if you fully trust the network."},
                            status_code=403)
    if request.method == "POST" and not same_origin(request):   # SEC-4: no requests made by other web sites
        return JSONResponse({"detail": "refused: this request came from another web site"}, status_code=403)
    if request.url.path not in ("/health", "/docs", "/openapi.json"):
        token = request.headers.get("x-api-key") or request.cookies.get("automl_token") or ""
        if not USERS.resolve(token):
            return JSONResponse({"detail": "login required: send your access token"}, status_code=401)
    return await call_next(request)


@app.middleware("http")
async def catch_everything(request: Request, call_next):
    """Outermost layer (added last): an error anywhere (middleware, reading the request, writing the answer) is
    logged with its traceback and answered in plain words, never a bare 'Internal Server Error' (REL-1)."""
    try:
        return await call_next(request)
    except Exception:
        log_unexpected(request.url.path)
        return JSONResponse({"detail": "the model server hit an unexpected problem (details are in its log). "
                                       "Please try again"}, status_code=500)


class Rows(BaseModel):
    rows: list[dict] = Field(..., min_length=1, max_length=10000)
    explain: bool = False


def clean_deep(v):
    if isinstance(v, dict):
        return {str(k): clean_deep(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean_deep(x) for x in v]
    return v.item() if hasattr(v, "item") else v


def log_unexpected(where: str):
    serving_log_unexpected(STORAGE / "logs/model_server.log", where)


@app.post("/predict/{name}")
def predict(name: str, req: Rows):
    try:
        return _predict(name, req)
    except HTTPException:
        raise
    except Exception:
        log_unexpected(f"/predict/{name}")
        raise HTTPException(500, "the model server hit an unexpected problem (details are in its log). "
                                 "Please try again; if it keeps happening, tell whoever runs the server") from None


def _predict(name: str, req: Rows):
    prod = REGISTRY.production(name)
    if not prod:
        raise HTTPException(404, f"no model in use called '{name}'")
    job = JOBS.get(prod["job_id"]) or {}
    try:
        out, notes, schema = MODELS.predict(prod["job_id"], job["task"], job["target"], req.rows, req.explain)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except FileNotFoundError as e:
        raise HTTPException(409, str(e))
    res = rows_response(out, notes, schema, req.explain, clean_deep)
    for p, i in zip(res["predictions"], REGISTRY.log(name, prod["job_id"], req.rows, out, drift_flags(out))):
        p["prediction_id"] = i
    return {**res, "model": name, "version": prod["version"], "job_id": prod["job_id"]}


@app.get("/health")
def health():
    return {"ok": True, "models_in_use": [m["name"] for m in REGISTRY.all() if m["production"]],
            "loaded_in_this_worker": list(MODELS.models)}
