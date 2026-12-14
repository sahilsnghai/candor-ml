"""
Remove old runs and datasets from storage/ (the UI/API data folder).

    python scripts/cleanup_storage.py --days 30 --dry-run   # show what would be deleted
    python scripts/cleanup_storage.py --days 30             # delete it
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from storage_cleanup import cleanup  # noqa: E402
import settings  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--days", type=float, required=True, help="delete items older than this many days")
ap.add_argument("--dry-run", action="store_true", help="only list what would be deleted")
ap.add_argument("--storage", default=settings.load()["storage_dir"], help="default: storage_dir from configuration.json")
args = ap.parse_args()

removed = cleanup(Path(args.storage), args.days, dry_run=args.dry_run)
verb = "would remove" if args.dry_run else "removed"
print(f"{verb} {len(removed)} item(s)")
for r in removed:
    print("  " + r)
