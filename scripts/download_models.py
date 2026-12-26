"""
Downloads the weights of the pretrained forecasting models (Chronos, Toto, TimesFM) from huggingface.co,
once. After that, forecast runs that only use downloaded models work with no internet at all (PRIV-1).

    python scripts/download_models.py                    # the pretrained models in params.yaml forecast.models
    python scripts/download_models.py timesfm3 toto2     # these models
    python scripts/download_models.py --all              # every pretrained model (several GB)
    python scripts/download_models.py --dry-run          # only say what would be downloaded

Saved to model_cache_dir from configuration.json (default: Hugging Face's own folder). Only model weights are
downloaded; your data never leaves this computer. Needs the optional extra:
uv sync --extra timeseries
"""
import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from forecasting import WEIGHTS, apply_model_cache_dir, hf_cached, license_notes, weights_needed  # noqa: E402

apply_model_cache_dir()   # model_cache_dir in configuration.json, as the server uses

ap = argparse.ArgumentParser(description="Download pretrained forecasting models once")
ap.add_argument("models", nargs="*", help=f"model ids (default: those in params.yaml). Pretrained: {list(WEIGHTS)}")
ap.add_argument("--all", action="store_true", help="every pretrained model")
ap.add_argument("--dry-run", action="store_true", help="only list what would be downloaded")
args = ap.parse_args()

if args.all:
    ids = list(WEIGHTS)
elif args.models:
    ids = args.models
else:
    ids = (yaml.safe_load((ROOT / "params.yaml").read_text()).get("forecast") or {}).get("models") or []
from forecasting import MODELS  # noqa: E402
bad = [m for m in ids if m not in MODELS]
if bad:
    print(f"ERROR: unknown model id(s) {bad}. Pretrained models: {list(WEIGHTS)}", file=sys.stderr)
    sys.exit(2)

for note in license_notes(ids):   # LIC-1
    print(f"NOTE: {note}")
repos = weights_needed(ids)
if not repos:
    print("None of these models need a download (only the pretrained ones do).")
for repo in repos:
    if hf_cached(repo):
        print(f"{repo}: already downloaded")
        continue
    print(f"{repo}: will download" if args.dry_run else f"{repo}: downloading ...", flush=True)
    if not args.dry_run:
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            print("ERROR: needs the optional extra: uv sync --extra timeseries", file=sys.stderr)
            sys.exit(2)
        snapshot_download(repo)
        print(f"{repo}: done")
