"""
Deletes old UI/API data from storage/ so it doesn't grow forever.

- runs:     finished (completed / failed / cancelled) runs older than N days.
            Running or queued runs are never touched.
- datasets: uploads older than N days that no remaining run uses.
"""
import json
import shutil
import time
from pathlib import Path


def _age_days(folder: Path) -> float:
    return (time.time() - folder.stat().st_mtime) / 86400


def cleanup(storage: Path, days: float, dry_run: bool = False) -> list:
    storage = Path(storage)
    runs, datasets = storage / "runs", storage / "datasets"
    removed, in_use = [], set()
    for job_file in sorted(runs.glob("*/job.json")):
        try:
            job = json.loads(job_file.read_text())
        except Exception:
            continue
        folder = job_file.parent
        finished = job.get("status") in ("completed", "failed", "cancelled")
        if finished and _age_days(folder) > days:
            removed.append(f"runs/{folder.name}")
            if not dry_run:
                shutil.rmtree(folder, ignore_errors=True)
        elif job.get("dataset_id"):
            in_use.add(job["dataset_id"])
    for folder in sorted(p for p in datasets.glob("*") if p.is_dir()):
        if folder.name not in in_use and _age_days(folder) > days:
            removed.append(f"datasets/{folder.name}")
            if not dry_run:
                shutil.rmtree(folder, ignore_errors=True)
    return removed
