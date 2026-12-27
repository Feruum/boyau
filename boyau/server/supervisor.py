import fcntl
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time


class Supervisor:
    def __init__(self, store, module):
        self.store, self.module = store, module
        self.active = {}
        self.pending = {}
        self.next_check = 0
        self.next_scan = time.monotonic() + 10
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.heartbeat = 0

    def start(self):
        self.lock = (self.store.root / "server.lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.store.recover()
        self.heartbeat = time.monotonic()
        self.thread.start()

    def close(self):
        self.stop.set()
        self.thread.join()
        self.lock.close()

    def run(self):
        try:
            while not self.stop.is_set():
                try:
                    self.tick()
                    self.heartbeat = time.monotonic()
                except Exception:
                    logging.getLogger(__name__).exception("Queue maintenance failed")
                self.stop.wait(0.25)
        finally:
            for jid, (process, _) in self.active.items():
                if jid not in self.pending:
                    self.kill(process)
                self.store.fail(jid, "restart")

    @staticmethod
    def kill(process):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()

    def tick(self):
        store = self.store
        if time.monotonic() >= self.next_scan:
            store.reconcile()
            self.next_scan = time.monotonic() + 10
        with store.db(True) as db:
            db.execute(
                "UPDATE jobs SET status='delete' WHERE expires<=? AND status!='delete'",
                (time.time(),),
            )
            statuses = dict(
                db.execute(
                    "SELECT id,status FROM jobs WHERE status IN ('cancel','delete')"
                )
            )
            check = self.active and time.monotonic() >= self.next_check
            budgets = {}
            if check:
                budgets = dict(
                    db.execute("SELECT id,reserved FROM jobs WHERE status='running'")
                )
                self.next_check = time.monotonic() + 1
        for jid, (proc, started) in list(self.active.items()):
            if jid not in self.pending:
                timeout = time.monotonic() - started > store.limits.timeout
                over = jid in budgets and store.size(store.root / jid) > budgets[jid]
                if (
                    jid not in statuses
                    and not over
                    and not timeout
                    and proc.poll() is None
                ):
                    continue
                self.kill(proc)
                self.pending[jid] = (
                    "disk" if over else "timeout" if timeout else "worker"
                )
            # Retry failed commits without signalling a potentially reused PID.
            store.fail(jid, self.pending[jid])
            del self.pending[jid]
            del self.active[jid]
        for jid, status in statuses.items():
            if status == "delete":
                folder = store.root / jid
                if folder.exists():
                    shutil.rmtree(folder)
                with store.db(True) as db:
                    db.execute("DELETE FROM jobs WHERE id=?", (jid,))
            else:
                store.fail(jid, None, expected="cancel")
        while len(self.active) < store.limits.workers and (jid := store.claim()):
            try:
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "boyau.server.worker",
                        str(store.root),
                        jid,
                        self.module,
                        json.dumps(vars(store.limits)),
                        str(os.getpid()),
                    ],
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                    env={
                        **os.environ,
                        "OPENBLAS_NUM_THREADS": "1",
                        "OMP_NUM_THREADS": "1",
                    },
                )
                self.active[jid] = proc, time.monotonic()
            except Exception:
                store.fail(jid, "worker")
                raise
