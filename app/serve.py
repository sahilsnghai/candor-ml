"""
Start the server with the settings from configuration.json (host, port, workers), safely.

    uv run python -m app.serve                      # UI + API on http://127.0.0.1:8000 (this computer only)
    uv run python -m app.serve --model-server       # prediction-only server (model_server_port)
    uv run python -m app.serve --host 0.0.0.0       # other computers too: needs login (users or api_token) ...
    uv run python -m app.serve --host 0.0.0.0 --insecure   # ... or this explicit opt-in (loud warning)

Without login, everyone who can reach the server is an admin: they can read every dataset, train, delete
and put models in use. So a network address (anything but 127.0.0.1 / localhost / ::1) needs login,
or --insecure (insecure_network: true in configuration.json).
"""
import argparse
import ipaddress
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT / "src"))
import settings  # noqa: E402

WARNING = ("\n" + "!" * 78 + "\n"
           "  WARNING: login is OFF and the server listens on {host}, so other computers can reach it.\n"
           "  Anyone who can reach port {port} is an admin: they can read every dataset, train, delete\n"
           "  runs and change models in use. Switch login on instead (python scripts/users.py add NAME\n"
           "  --role admin) unless you fully trust this network.\n" + "!" * 78 + "\n")


def is_local(host: str) -> bool:
    """127.0.0.1, ::1, localhost: only this computer can connect."""
    if host in ("localhost", "testclient"):   # testclient = FastAPI's test client
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or bool(getattr(ip, "ipv4_mapped", None) and ip.ipv4_mapped.is_loopback)


def same_origin(request, allowed=()) -> bool:
    """SEC-4: may this request change things? True when it has no Origin / Referer (a program such as curl, not a
    browser), or comes from this server itself (same host and port) or from an allowed site. A browser always
    sends Origin with a cross-site POST, so another web page can't make your browser change things here.
    "null" (sandboxed page, file://) is a browser and is refused."""
    from urllib.parse import urlsplit
    origin = request.headers.get("origin") or request.headers.get("referer")
    if not origin:
        return True
    parts = urlsplit(origin)
    if f"{parts.scheme}://{parts.netloc}" in allowed:
        return True
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or ""
    return bool(parts.netloc) and parts.netloc.lower() == host.lower()


def login_enabled(cfg: dict) -> bool:
    from app.users import Users
    return Users(cfg["users_file"], cfg["api_token"]).enabled


def run_uvicorn(**kw):
    import uvicorn
    uvicorn.run(**kw)


def main(argv=None) -> str:
    """Returns the warning text it printed (empty if none); exits with a plain message when refused."""
    try:
        cfg = settings.load()
    except settings.SettingsError as e:
        raise SystemExit(f"Settings problem: {e}")
    ap = argparse.ArgumentParser(description="Start the server with configuration.json")
    ap.add_argument("--host", default=cfg["host"], help=f"default {cfg['host']} (configuration.json: host)")
    ap.add_argument("--port", type=int, help="default: port (or model_server_port) from configuration.json")
    ap.add_argument("--workers", type=int, default=cfg["workers"])
    ap.add_argument("--model-server", action="store_true", help="start the prediction-only server")
    ap.add_argument("--insecure", action="store_true",
                    help="allow a network address WITHOUT login (same as insecure_network: true)")
    ap.add_argument("--reload", action="store_true", help="restart when code changes (development)")
    args = ap.parse_args(argv)
    port = args.port or (cfg["model_server_port"] if args.model_server else cfg["port"])
    warning = ""
    if not is_local(args.host) and not login_enabled(cfg):
        if not (args.insecure or cfg["insecure_network"]):
            # in a container the server must listen on 0.0.0.0; whether that reaches the network depends on how the
            # port is published, which only the docker command shows, so the user opts in there
            docker = ("\nIn Docker, for this computer only:  docker run --rm -p 127.0.0.1:8000:8000 "
                      "-e AUTOML_INSECURE_NETWORK=true -v candor-data:/app/storage ghcr.io/sahilsnghai/candor-ml:latest"
                      if Path("/.dockerenv").exists() else "")
            raise SystemExit(
                f"Refusing to start on {args.host}: login is off, so anyone on the network would be an admin.\n"
                "Either switch login on (python scripts/users.py add NAME --role admin, or api_token in "
                "configuration.json),\nor use 127.0.0.1 (this computer only), or add --insecure if you fully "
                f"trust this network.{docker}")
        warning = WARNING.format(host=args.host, port=port)
        print(warning, file=sys.stderr, flush=True)
    import os
    if args.insecure:   # the server process shows the UI banner and accepts other computers
        os.environ["AUTOML_INSECURE_NETWORK"] = "1"
    run_uvicorn(app="app.model_server:app" if args.model_server else "app.main:app", host=args.host, port=port,
                workers=None if args.reload else args.workers, reload=args.reload)
    return warning


if __name__ == "__main__":
    main()
