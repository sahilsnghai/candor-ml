"""
Job state in SQLite (storage/automl.db), shared by every server process (ISSUES E-1).

- Several uvicorn workers (or several servers on one disk) can run at once: each claims queued jobs
  with one atomic UPDATE, and the AUTOML_MAX_JOBS limit is checked inside the same transaction.
- A running job's worker writes a heartbeat. If the worker dies (restart, crash, kill), another or
  the restarted worker puts the job back in the queue and it continues from the first unfinished stage.
- runs/<job_id>/job.json stays as a readable copy of each job (and old runs are imported from it).
"""
import json
import os
import socket
import sqlite3
import time
from pathlib import Path

STALE_SECONDS = 30        # no heartbeat for this long = the worker is gone
MAX_ATTEMPTS = 3          # a job that keeps killing its worker is failed after this many tries
HOST = socket.gethostname()


def worker_alive(worker: str) -> bool:
    """Workers are 'host:pid'. On this host we can check directly whether the process still exists."""
    host, _, pid = (worker or "").rpartition(":")
    if host != HOST or not pid.isdigit():
        return True   # another machine: rely on the heartbeat
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class JobStore:
    def __init__(self, db_path: Path, runs_dir: Path):
        self.db, self.runs = Path(db_path), Path(runs_dir)
        with self._conn() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("""CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY, status TEXT, created_at TEXT, dataset_id TEXT, owner TEXT,
                worker TEXT, heartbeat REAL, attempts INTEGER DEFAULT 0, data TEXT)""")
            c.execute("CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status, created_at)")

    def _conn(self):
        return sqlite3.connect(self.db, timeout=30, isolation_level=None)

    # ------------------------------------------------------------ rows <-> dicts
    def _mirror(self, job: dict):
        d = self.runs / job["job_id"]
        if d.exists():
            tmp = d / "job.json.tmp"
            tmp.write_text(json.dumps(job, indent=2, default=str))
            tmp.replace(d / "job.json")

    def _write(self, c, job: dict):
        c.execute("""INSERT INTO jobs (job_id, status, created_at, dataset_id, owner, worker, heartbeat, attempts, data)
                     VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(job_id) DO UPDATE SET status=excluded.status,
                     dataset_id=excluded.dataset_id, owner=excluded.owner, worker=excluded.worker,
                     heartbeat=excluded.heartbeat, attempts=excluded.attempts, data=excluded.data""",
                  (job["job_id"], job.get("status"), job.get("created_at"), job.get("dataset_id"), job.get("owner"),
                   job.get("worker"), job.get("heartbeat"), job.get("attempts", 0), json.dumps(job, default=str)))

    def _import(self, job_id: str):
        """A job that only exists as job.json (older version, or written by hand)."""
        f = self.runs / job_id / "job.json"
        if not f.exists():
            return None
        try:
            job = json.loads(f.read_text())
        except ValueError:
            return None
        with self._conn() as c:
            self._write(c, job)
        return job

    def put(self, job: dict):
        with self._conn() as c:
            self._write(c, job)
        self._mirror(job)

    def get(self, job_id: str):
        with self._conn() as c:
            row = c.execute("SELECT data FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        return json.loads(row[0]) if row else self._import(job_id)

    def update(self, job_id: str, **kw) -> dict:
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            row = c.execute("SELECT data FROM jobs WHERE job_id=?", (job_id,)).fetchone()
            job = json.loads(row[0]) if row else (self._import(job_id) or {"job_id": job_id})
            job.update(kw)
            self._write(c, job)
            c.execute("COMMIT")
        self._mirror(job)
        return job

    def all(self) -> list:
        with self._conn() as c:
            rows = [json.loads(r[0]) for r in c.execute("SELECT data FROM jobs")]
        known = {j["job_id"] for j in rows}
        gone = [j["job_id"] for j in rows if not (self.runs / j["job_id"]).exists()]
        if gone:   # run folder deleted (storage cleanup): forget the job
            with self._conn() as c:
                c.executemany("DELETE FROM jobs WHERE job_id=?", [(g,) for g in gone])
        rows = [j for j in rows if j["job_id"] not in gone]
        for f in self.runs.glob("*/job.json"):
            if f.parent.name not in known and (job := self._import(f.parent.name)):
                rows.append(job)
        return rows

    def delete(self, job_id: str):
        with self._conn() as c:
            c.execute("DELETE FROM jobs WHERE job_id=?", (job_id,))

    # ------------------------------------------------------------ queue
    def claim(self, worker: str, max_running: int):
        """Atomically take the oldest queued job if fewer than max_running jobs run (all workers)."""
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            running = c.execute("SELECT COUNT(*) FROM jobs WHERE status='running'").fetchone()[0]
            row = None if running >= max_running else c.execute(
                "SELECT data FROM jobs WHERE status='queued' ORDER BY created_at LIMIT 1").fetchone()
            if not row:
                c.execute("COMMIT")
                return None
            job = json.loads(row[0])
            job.update(status="running", worker=worker, heartbeat=time.time(),
                       attempts=int(job.get("attempts", 0)) + 1)
            self._write(c, job)
            c.execute("COMMIT")
        self._mirror(job)
        return job

    def beat(self, job_id: str, worker: str) -> str:
        """Heartbeat; returns the job's current status (so the worker notices a cancel from elsewhere)."""
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            row = c.execute("SELECT data FROM jobs WHERE job_id=?", (job_id,)).fetchone()
            if not row:
                c.execute("COMMIT")
                return "deleted"
            job = json.loads(row[0])
            if job.get("worker") == worker and job.get("status") == "running":
                job["heartbeat"] = time.time()
                self._write(c, job)
            c.execute("COMMIT")
        return job.get("status")

    def requeue_stale(self) -> list:
        """Running jobs whose worker is gone go back to the queue (or fail after MAX_ATTEMPTS)."""
        now, changed = time.time(), []
        with self._conn() as c:
            rows = [json.loads(r[0]) for r in c.execute("SELECT data FROM jobs WHERE status='running'")]
        for job in rows:
            stale = (now - float(job.get("heartbeat") or 0)) > STALE_SECONDS or not worker_alive(job.get("worker"))
            if not stale:
                continue
            stage, pid = job.get("stage"), job.get("proc_pid")
            exitf = self.runs / job["job_id"] / f".exit_{stage}"
            still_running = pid and (job.get("worker") or "").startswith(HOST + ":") and worker_alive(f"{HOST}:{pid}")
            if still_running or (pid and exitf.exists()):
                # the stage process survived the restart (it writes to log.txt, not to the dead server):
                # adopt it instead of starting the stage again
                self.update(job["job_id"], status="queued", worker=None, adopt={"stage": stage, "pid": pid},
                            attempts=max(int(job.get("attempts", 1)) - 1, 0),
                            message=f"Server restarted; following the running '{stage}' stage again")
                changed.append(job["job_id"])
                continue
            kill_orphan(job)
            if int(job.get("attempts", 0)) >= MAX_ATTEMPTS:
                self.update(job["job_id"], status="failed", worker=None, finished_at=_now(),
                            error=f"The server stopped {MAX_ATTEMPTS} times while running this job.")
            else:
                done = job.get("stages_done") or []
                self.update(job["job_id"], status="queued", worker=None, resumed=True,
                            message=f"Resuming after a server restart{f' (after {done[-1]})' if done else ''}")
            changed.append(job["job_id"])
        return changed


def kill_orphan(job: dict):
    """The stage process of a dead worker can still be running in its own process group: stop it."""
    pid = job.get("proc_pid")
    if pid and (job.get("worker") or "").startswith(HOST + ":"):
        try:
            os.killpg(int(pid), 15)
        except (ProcessLookupError, PermissionError, OSError):
            pass


def _now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
