"""
Models in use (ISSUES E-4) and serving (E-8). Shared by the main API (app/main.py) and the separate
model server (app/model_server.py); both read the same SQLite file (storage/automl.db).

- Registry: give a finished run a name ("churn") and put it in use. The name stays stable while the
  run behind it changes; earlier versions are kept (archived) so you can go back.
- Prediction log: every prediction made through a name is stored with an id. Later, send the real
  outcome for that id (feedback) and the monitor compares live quality with the exam score.
- Model cache: each process keeps up to 5 models loaded, with one lock PER MODEL (not one for all),
  so different models predict in parallel; run more processes for more throughput.
"""
import json
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Registry:
    def __init__(self, db_path: Path, runs_dir: Path):
        self.db, self.runs = Path(db_path), Path(runs_dir)
        with self._conn() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("""CREATE TABLE IF NOT EXISTS registry (name TEXT, version INTEGER, job_id TEXT, status TEXT,
                         promoted_by TEXT, promoted_at TEXT, note TEXT, PRIMARY KEY (name, version))""")
            c.execute("""CREATE TABLE IF NOT EXISTS predictions (id TEXT PRIMARY KEY, name TEXT, job_id TEXT,
                         ts REAL, day TEXT, row TEXT, prediction TEXT, score REAL, drift INTEGER,
                         actual TEXT, actual_at REAL)""")
            c.execute("CREATE INDEX IF NOT EXISTS predictions_name_day ON predictions(name, day)")
            # a name belongs to the person who first put it in use (SEC-2); names from before this table
            # existed get the person who promoted their version 1
            c.execute("CREATE TABLE IF NOT EXISTS registry_owner (name TEXT PRIMARY KEY, owner TEXT, since TEXT)")
            c.execute("""INSERT OR IGNORE INTO registry_owner SELECT name, promoted_by, promoted_at FROM registry r
                         WHERE version = (SELECT MIN(version) FROM registry WHERE name = r.name)""")
            # optional key per name, so an app can send outcomes without the owner's own token
            c.execute("CREATE TABLE IF NOT EXISTS feedback_keys (name TEXT PRIMARY KEY, key_sha256 TEXT, "
                      "created_by TEXT, created_at TEXT)")

    def _conn(self):
        return sqlite3.connect(self.db, timeout=30, isolation_level=None)

    # ------------------------------------------------------------ registry
    def owner(self, name: str):
        with self._conn() as c:
            r = c.execute("SELECT owner FROM registry_owner WHERE name=?", (name,)).fetchone()
        return r[0] if r else None

    def promote(self, name: str, job_id: str, user: str, note: str = None, admin: bool = False) -> dict:
        """Puts job_id in use as a new version of `name`. The first person to promote a name owns it; after that
        only they (or an admin) may promote. Raises PermissionError otherwise. Checked inside the same
        transaction, so two people claiming a new name at once can't both win."""
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            c.execute("INSERT OR IGNORE INTO registry_owner VALUES (?,?,?)", (name, user, _now_iso()))
            owner = c.execute("SELECT owner FROM registry_owner WHERE name=?", (name,)).fetchone()[0]
            if owner != user and not admin:
                c.execute("ROLLBACK")
                raise PermissionError(owner)
            v = c.execute("SELECT COALESCE(MAX(version), 0) FROM registry WHERE name=?", (name,)).fetchone()[0] + 1
            c.execute("UPDATE registry SET status='archived' WHERE name=? AND status='production'", (name,))
            c.execute("INSERT INTO registry VALUES (?,?,?,?,?,?,?)", (name, v, job_id, "production", user, _now_iso(), note))
            c.execute("COMMIT")
        return self.production(name)

    def retire(self, name: str) -> bool:
        with self._conn() as c:
            n = c.execute("UPDATE registry SET status='archived' WHERE name=? AND status='production'", (name,)).rowcount
        return n > 0

    def production(self, name: str):
        with self._conn() as c:
            r = c.execute("SELECT name, version, job_id, promoted_by, promoted_at, note FROM registry "
                          "WHERE name=? AND status='production'", (name,)).fetchone()
        return dict(zip(("name", "version", "job_id", "promoted_by", "promoted_at", "note"), r)) if r else None

    def all(self) -> list:
        with self._conn() as c:
            rows = c.execute("SELECT name, version, job_id, status, promoted_by, promoted_at, note FROM registry "
                             "ORDER BY name, version DESC").fetchall()
            counts = dict(c.execute("SELECT name, COUNT(*) FROM predictions GROUP BY name").fetchall())
            owners = dict(c.execute("SELECT name, owner FROM registry_owner").fetchall())
            keys = {r[0] for r in c.execute("SELECT name FROM feedback_keys")}
        out = {}
        for name, v, job, status, by, at, note in rows:
            e = out.setdefault(name, {"name": name, "owner": owners.get(name), "feedback_key": name in keys,
                                      "production": None, "versions": [], "predictions": counts.get(name, 0)})
            item = {"version": v, "job_id": job, "status": status, "promoted_by": by, "promoted_at": at, "note": note}
            e["versions"].append(item)
            if status == "production":
                e["production"] = item
        return list(out.values())

    def names_using(self, job_id: str) -> list:
        with self._conn() as c:
            return [r[0] for r in c.execute("SELECT name FROM registry WHERE job_id=? AND status='production'", (job_id,))]

    # ------------------------------------------------------------ feedback keys
    def new_feedback_key(self, name: str, user: str) -> str:
        """A new key for sending outcomes to `name` (replaces the old one). Only its hash is stored."""
        import hashlib
        import secrets
        key = "fb_" + secrets.token_urlsafe(24)
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO feedback_keys VALUES (?,?,?,?)",
                      (name, hashlib.sha256(key.encode()).hexdigest(), user, _now_iso()))
        return key

    def revoke_feedback_key(self, name: str) -> bool:
        with self._conn() as c:
            return c.execute("DELETE FROM feedback_keys WHERE name=?", (name,)).rowcount > 0

    def feedback_key_ok(self, name: str, key: str) -> bool:
        import hashlib
        import hmac
        if not key:
            return False
        with self._conn() as c:
            r = c.execute("SELECT key_sha256 FROM feedback_keys WHERE name=?", (name,)).fetchone()
        return bool(r) and hmac.compare_digest(r[0], hashlib.sha256(key.encode()).hexdigest())

    # ------------------------------------------------------------ prediction log + feedback
    def log(self, name: str, job_id: str, rows: list, out: pd.DataFrame, drift) -> list:
        """drift: one 0/1 per row (see drift_flags), or one number for every row."""
        drift = list(drift) if isinstance(drift, (list, tuple)) else [int(drift)] * len(rows)
        ts, day = time.time(), datetime.now(timezone.utc).strftime("%Y-%m-%d")
        ids = [uuid.uuid4().hex[:16] for _ in rows]
        score = out["prediction_score"] if "prediction_score" in out else [None] * len(rows)
        with self._conn() as c:
            c.executemany("INSERT INTO predictions (id, name, job_id, ts, day, row, prediction, score, drift) "
                          "VALUES (?,?,?,?,?,?,?,?,?)",
                          [(i, name, job_id, ts, day, json.dumps(r, default=str), str(p),
                            None if s is None or pd.isna(s) else float(s), d)
                           for i, r, p, s, d in zip(ids, rows, out["prediction_label"], score, drift)])
        return ids

    def feedback(self, name: str, items: list) -> int:
        """items: [{prediction_id, actual}] -> how many were found and updated."""
        with self._conn() as c:
            return sum(c.execute("UPDATE predictions SET actual=?, actual_at=? WHERE id=? AND name=?",
                                 (str(it["actual"]), time.time(), it["prediction_id"], name)).rowcount for it in items)

    def monitor(self, name: str, days: int = 30) -> dict:
        since = time.time() - days * 86400
        with self._conn() as c:
            df = pd.read_sql_query("SELECT job_id, day, prediction, score, drift, actual FROM predictions "
                                   "WHERE name=? AND ts>=? ORDER BY ts", c, params=(name, since))
        return df


def live_quality(df: pd.DataFrame, task: str, positive: str = None) -> dict:
    """Scores on the predictions whose real outcome came back (feedback)."""
    fb = df[df["actual"].notna()]
    if fb.empty:
        return {"rows_with_outcome": 0}
    out = {"rows_with_outcome": int(len(fb))}
    if task == "regression":
        a, p = pd.to_numeric(fb["actual"], errors="coerce"), pd.to_numeric(fb["prediction"], errors="coerce")
        ok = a.notna() & p.notna()
        out["mae"] = round(float((a[ok] - p[ok]).abs().mean()), 4) if ok.any() else None
        return out
    a, p = fb["actual"].astype(str), fb["prediction"].astype(str)
    out["accuracy"] = round(float((a == p).mean()), 4)
    if positive is not None:
        tp = int(((a == positive) & (p == positive)).sum())
        out["recall"] = round(tp / max(int((a == positive).sum()), 1), 4)
        out["precision"] = round(tp / max(int((p == positive).sum()), 1), 4)
    return out


def monitor_report(df: pd.DataFrame, task: str, schema: dict, test_scores: dict, test_ci: dict) -> dict:
    """Daily volume, confidence and drift, live quality vs the exam, and plain-English warnings."""
    positive = (schema or {}).get("positive_label")
    daily = []
    for day, g in df.groupby("day"):
        d = {"day": day, "predictions": int(len(g)), "with_drift_warning": round(float((g["drift"] > 0).mean()), 3)}
        if g["score"].notna().any():
            d["average_confidence"] = round(float(g["score"].mean()), 4)
        if positive is not None:
            d["share_positive"] = round(float((g["prediction"].astype(str) == positive).mean()), 4)
        elif task == "regression":
            d["average_prediction"] = round(float(pd.to_numeric(g["prediction"], errors="coerce").mean()), 4)
        d.update({k: v for k, v in live_quality(g, task, positive).items() if k != "rows_with_outcome"})
        daily.append(d)
    live = live_quality(df, task, positive)
    warnings = []
    for key in ("accuracy", "recall", "precision", "mae"):
        if live.get(key) is None or (test_scores or {}).get(key) is None or live["rows_with_outcome"] < 30:
            continue
        lo_hi = (test_ci or {}).get(key)
        worse = live[key] > (lo_hi[1] if lo_hi else test_scores[key] * 1.1) if key == "mae" else \
            live[key] < (lo_hi[0] if lo_hi else test_scores[key] - 0.05)
        if worse:
            warnings.append(f"Live {key} is {live[key]:g} on {live['rows_with_outcome']} rows with a known outcome, "
                            f"clearly worse than the exam ({test_scores[key]:g}). The world may have changed: "
                            "consider retraining on recent data.")
    if len(df) and (df["drift"] > 0).mean() > 0.2:
        warnings.append(f"{(df['drift'] > 0).mean():.0%} of recent predictions were for rows with values the "
                        "model never saw in training (out of range, or a new category). Those answers are "
                        "guesses: check where the data comes from, or retrain on recent data.")
    if live["rows_with_outcome"] == 0 and len(df):
        warnings.append("No real outcomes sent back yet, so live quality is unknown. Send them to "
                        "POST /api/models/<name>/feedback with the prediction ids.")
    return {"predictions": int(len(df)), "daily": daily, "live": live, "exam": test_scores, "warnings": warnings}


class ModelCache:
    """Loaded PyCaret models of finished runs, one lock per model, at most `size` per process."""

    def __init__(self, runs_dir: Path, size: int = 5):
        self.runs, self.size = Path(runs_dir), size
        self.models: OrderedDict = OrderedDict()
        self.lock = threading.Lock()
        # One model load at a time per process (REL-1): PyCaret's load_model swaps sys.stdout / sys.stderr while
        # it checks library versions, so two loads at once (a burst of requests right after start) could fail
        # with "Bad file descriptor". Loads are rare and short; predictions keep their own per-model locks.
        self.load_lock = threading.Lock()

    def _cached(self, job_id: str):
        with self.lock:
            if job_id in self.models:
                self.models.move_to_end(job_id)
                return self.models[job_id]
        return None

    def get(self, job_id: str, task: str, target: str):
        entry = self._cached(job_id)
        if entry:
            return entry
        run = self.runs / job_id
        if not (run / "models/model.pkl").exists():
            raise FileNotFoundError("model not ready - the job must be completed")
        from utils import load_schema, pycaret_module
        with self.load_lock:
            entry = self._cached(job_id)   # another request may have loaded it while we waited
            if entry:
                return entry
            pc = pycaret_module(task)
            entry = (pc, pc.load_model(str(run / "models/model"), verbose=False), load_schema(run), target,
                     threading.Lock())
            with self.lock:
                self.models[job_id] = entry
                while len(self.models) > self.size:   # keep memory bounded
                    self.models.popitem(last=False)
        return entry

    def drop(self, job_id: str):
        with self.lock:
            self.models.pop(job_id, None)

    def predict(self, job_id: str, task: str, target: str, rows: list, explain: bool = False,
                explain_method: str = "auto"):
        """Returns (out_df, notes, schema). Raises ValueError for column problems (-> HTTP 422)."""
        from utils import predict_frame
        pc, model, schema, target, lock = self.get(job_id, task, target)
        with lock:   # PyCaret's predict_model isn't safe to call twice at once on one model
            out, notes = predict_frame(pc, model, pd.DataFrame(rows), schema, target=target,
                                       explain=500 if explain else 0, run_root=self.runs / job_id,
                                       explain_method=explain_method)
        return out, notes, schema


def log_unexpected(log_file: Path, where: str):
    """Write the current traceback to the real stderr and to log_file. Once PyCaret is imported, uvicorn's error
    log and sys.stderr no longer reach the console, so unexpected errors left no trace (REL-1)."""
    import os
    import sys
    import traceback
    text = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} ERROR in {where} (pid {os.getpid()}):\n" \
           f"{traceback.format_exc()}"
    print(text, file=sys.__stderr__, flush=True)
    try:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a") as f:
            f.write(text + "\n")
    except OSError:
        pass


def drift_flags(out: pd.DataFrame) -> list:
    """One 0/1 per predicted row: 1 if that row has a value the model never saw in training (REL-3)."""
    flags = out.attrs.get("drift_rows") or []
    return flags if len(flags) == len(out) else [0] * len(out)


def rows_response(out: pd.DataFrame, notes: list, schema: dict, explain: bool, clean_deep) -> dict:
    pred_cols = [c for c in out.columns if c.startswith(("prediction", "reason_"))]
    res = {"rows": len(out), "notes": notes, "threshold": (schema or {}).get("threshold"),
           "predictions": json.loads(out[pred_cols].to_json(orient="records"))}
    if explain:
        # effect: change in the chance of the answer (0-1) or in the predicted value, vs typical values
        res["reasons"] = clean_deep(out.attrs.get("reasons", []))
        res["reason_effect_unit"] = out.attrs.get("reason_kind")
        res["reason_method"] = out.attrs.get("reason_method")
    return res
