"""SQLite is both the queue and the source of truth for completed revisions."""

import json
import math
import os
import secrets
import shutil
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from ..herd import bounds
from ..settings import ASPECTS


@dataclass(frozen=True)
class Limits:
    upload: int = 200 * 1024**2
    seconds: int = 12
    side: int = 4096
    pixels: int = 4096 * 2160
    working: int = 1024
    frames: int = 180
    session: int = 3
    ip: int = 10
    disk: int = 10 * 1024**3
    ttl: int = 86400
    workers: int = 1
    timeout: int = 10800

    @classmethod
    def load(cls):
        values = {
            k: int(os.getenv("BOYAU_" + k.upper(), v)) for k, v in asdict(cls()).items()
        }
        if min(values.values()) < 1:
            raise ValueError("Limits must be positive")
        return cls(**values)


class Problem(Exception):
    def __init__(self, code, status=400):
        self.code, self.status = code, status


class Store:
    def __init__(self, root, limits):
        self.root = Path(root).resolve()
        self.limits = limits
        self.overhead = 0

    @contextmanager
    def db(self, write=False):
        db = sqlite3.connect(self.root / "jobs.sqlite", timeout=5)
        db.row_factory = sqlite3.Row
        try:
            with db:
                if write:
                    db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def init(self):
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self.db() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS jobs(
                    id TEXT PRIMARY KEY, owner TEXT, ip TEXT, expires REAL,
                    status TEXT, queued REAL, task TEXT DEFAULT '{}',
                    info TEXT DEFAULT '{}', settings TEXT DEFAULT '{}',
                    state TEXT DEFAULT '{}', selected TEXT DEFAULT '[]',
                    stage TEXT DEFAULT '', done INTEGER DEFAULT 0, total INTEGER DEFAULT 0,
                    error TEXT, revision INTEGER DEFAULT 0, reserved INTEGER DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS queue ON jobs(status,queued);
                CREATE TABLE IF NOT EXISTS secret(key BLOB);
            """)
            db.execute(
                "INSERT INTO secret SELECT ? WHERE NOT EXISTS (SELECT 1 FROM secret)",
                (secrets.token_bytes(32),),
            )
            key = db.execute("SELECT key FROM secret").fetchone()[0]
        self.reconcile()
        return key

    @staticmethod
    def size(path):
        size = 0
        for folder, _, files in os.walk(path):
            for name in files:
                try:
                    size += os.stat(
                        os.path.join(folder, name), follow_symlinks=False
                    ).st_size
                except FileNotFoundError:
                    pass
        return size

    def usage(self):
        return {
            p.name: self.size(p)
            if p.is_dir() and not p.is_symlink()
            else p.lstat().st_size
            for p in self.root.iterdir()
            if p.exists()
        }

    def reconcile(self):
        # Scan outside the writer transaction. Only refresh directories that
        # stayed idle throughout the scan. Writers already reserve their full size.
        with self.db() as db:
            idle = db.execute("""SELECT id,status,revision,reserved FROM jobs
                WHERE status NOT IN ('upload','editing','running','cancel','delete')""").fetchall()
        sizes = self.usage()
        with self.db(True) as db:
            for jid, status, revision, reserved in idle:
                size = sizes.get(jid, 0)
                if size != reserved:
                    db.execute(
                        """UPDATE jobs SET reserved=?
                        WHERE id=? AND status=? AND revision=? AND reserved=?""",
                        (size, jid, status, revision, reserved),
                    )
            for (jid,) in db.execute("SELECT id FROM jobs"):
                sizes.pop(jid, None)
            self.overhead = sum(sizes.values())

    def available(self, db):
        used = db.execute("SELECT coalesce(sum(reserved),0) FROM jobs").fetchone()[0]
        return self.limits.disk - self.overhead - used

    def reserve(self, db, size):
        if size > self.available(db):
            raise Problem("disk", 507)

    def workspace(self, task, state, info):
        op = task["op"]
        if op == "probe":
            return 65536  # Probe metadata and small temporary files.
        if op == "proxy":
            return self.limits.upload
        if op == "draft":
            cfg = task["settings"]
            count = math.ceil((cfg["end"] - cfg["start"]) * cfg["fps"])
            return (
                count
                * min(cfg["max_side"], max(info["width"], info["height"])) ** 2
                * 6
            )
        frames = state["frames"]
        # Temporary composited RGB sequence, including the ping-pong return.
        extra = 0
        cfg = task.get("settings", {})
        count = frames["count"] * (2 if cfg.get("mode") == "pingpong" else 1)
        if cfg.get("herd", 1) > 1:
            # Reserve both the RGBA sequence and ZIP, plus RGB staging.
            mode = cfg.get("mode", "loop")
            # Before tracking, allow a full frame of drift across a loop.
            pad = 2 if mode == "loop" else 1
            size = frames["width"] * pad, frames["height"] * pad
            w, h, *_ = bounds(cfg["herd"], cfg.get("herd_spread", .5), size, *size)
            pixels = min(4096, math.ceil(w) + 10) * min(4096, math.ceil(h) + 10)
            extra = pixels * (count * 8 + 4)
            if cfg.get("background") and not cfg.get("aspect"):
                extra += pixels * count * 4
        elif cfg.get("background") and not cfg.get("aspect"):
            extra = frames["width"] * frames["height"] * (8 * frames["count"] + 4)
        if cfg.get("background") and cfg.get("aspect"):
            extra += math.prod(ASPECTS[cfg["aspect"]]) * 4 * (count + 1)
        if cfg.get("background") and cfg.get("sound", "none") != "none":
            extra += 24 * 1024**2
        # Masks, RGBA frames and temporary exports, per selected subject.
        return (
            frames["width"]
            * frames["height"]
            * frames["count"]
            * len(task["subjects"])
            * 20
            + extra + 65536
        )

    def create(self, owner, ip, size):
        jid = secrets.token_hex(16)
        with self.db(True) as db:
            for key, value, limit in (
                ("owner", owner, self.limits.session),
                ("ip", ip, self.limits.ip),
            ):
                if (
                    db.execute(
                        f"SELECT count(*) FROM jobs WHERE {key}=?", (value,)
                    ).fetchone()[0]
                    >= limit
                ):
                    raise Problem("jobs", 429)
            self.reserve(db, size)
            db.execute(
                """INSERT INTO jobs(id,owner,ip,expires,status,reserved)
                          VALUES(?,?,?,?,'upload',?)""",
                (jid, owner, ip, time.time() + self.limits.ttl, size),
            )
            (self.root / jid).mkdir(mode=0o700)
        return jid

    @staticmethod
    def get(db, jid, owner):
        row = db.execute(
            "SELECT * FROM jobs WHERE id=? AND owner=? AND status!='delete' AND expires>?",
            (jid, owner, time.time()),
        ).fetchone()
        if not row:
            raise Problem("missing", 404)
        return row

    @staticmethod
    def idle(row):
        if row["status"] in ("running", "queued", "cancel", "upload", "editing"):
            raise Problem("busy", 409)

    def enqueue(self, db, jid, task):
        if json.loads(task)["op"] in ("probe", "edit"):
            db.execute(
                "UPDATE jobs SET reserved=? WHERE id=?",
                (self.size(self.root / jid), jid),
            )
        db.execute(
            """UPDATE jobs SET status='queued', queued=?,task=?,error=NULL,stage='',
                      done=0,total=0 WHERE id=?""",
            (time.time(), task, jid),
        )

    def recover(self):
        with self.db(True) as db:
            db.execute("UPDATE jobs SET status='delete' WHERE status='upload'")
            interrupted = db.execute(
                "SELECT id,status FROM jobs WHERE status IN ('cancel','running','editing')"
            ).fetchall()
        for jid, status in interrupted:
            self.fail(jid, "restart", expected=status)

    def claim(self):
        with self.db(True) as db:
            row = db.execute(
                """SELECT id,task,state,info,reserved FROM jobs WHERE status='queued' AND expires>?
                                ORDER BY queued,rowid LIMIT 1""",
                (time.time(),),
            ).fetchone()
            if row:
                # A new extraction may replace all frame files. Never advertise
                # an older generation after cancelling or losing the worker.
                task = json.loads(row["task"])
                state = json.loads(row["state"])
                needed = self.workspace(task, state, json.loads(row["info"]))
                if needed + row["reserved"] > self.limits.disk:
                    db.execute(
                        "UPDATE jobs SET status='failed',error='disk' WHERE id=?",
                        (row[0],),
                    )
                    return None
                if needed > self.available(db):
                    return None
                if task["op"] == "draft":
                    db.execute(
                        """UPDATE jobs SET state='{}',selected='[]',settings=? WHERE id=?""",
                        (json.dumps(task["settings"]), row[0]),
                    )
                elif task["op"] in ("finish", "points"):
                    state.update(exports=[], checks=[], loops=[])
                    db.execute(
                        "UPDATE jobs SET state=?,selected='[]' WHERE id=?",
                        (json.dumps(state), row[0]),
                    )
                elif task["op"] in ("repaint", "edit"):
                    state["exports"] = []
                    db.execute(
                        "UPDATE jobs SET state=? WHERE id=?",
                        (json.dumps(state), row[0]),
                    )
                db.execute(
                    "UPDATE jobs SET status='running',reserved=reserved+? WHERE id=?",
                    (needed, row[0]),
                )
                return row[0]

    def fail(self, jid, error, expected="running"):
        with self.db(True) as db:
            row = db.execute(
                "SELECT * FROM jobs WHERE id=? AND status=?", (jid, expected)
            ).fetchone()
            if not row:
                return
            folder = self.root / jid
            size = self.size(folder)
            # Older servers left running jobs with no recorded allowance.
            if (row["reserved"] and size > row["reserved"]) or error == "disk":
                error = "disk"
                # Discard this job's incomplete generation, retaining the
                # source, browser proxy and any hand edits for recovery.
                edited = folder / "masks/edited"
                if edited.exists():
                    edited.rename(folder / ("previous-edits-" + secrets.token_hex(8)))
                for path in folder.iterdir():
                    if path.name in ("source", "browser.mp4", "background.jpg", "sound.m4a") or path.name.startswith(
                        "previous-edits-"
                    ):
                        continue
                    if path.is_dir() and not path.is_symlink():
                        shutil.rmtree(path)
                    else:
                        path.unlink()
                db.execute(
                    "UPDATE jobs SET state='{}',selected='[]' WHERE id=?", (jid,)
                )
                size = self.size(folder)
            status = "failed"
            if expected == "cancel" and error != "disk":
                status, error = "cancelled", None
            db.execute(
                """UPDATE jobs SET status=?,error=?,reserved=?
                          WHERE id=? AND status=?""",
                (status, error, size, jid, expected),
            )
