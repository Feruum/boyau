import json
import sqlite3
import time
from unittest.mock import Mock

import pytest

from boyau.server.store import Limits, Store
from boyau.server.supervisor import Supervisor


def queued(store, op="probe"):
    jid = store.create("owner", "ip", 1)
    (store.root / jid / "source").write_bytes(b"x")
    with store.db(True) as db:
        store.enqueue(db, jid, json.dumps({"op": op}))
    return jid


def test_reserve_and_reconcile(tmp_path, monkeypatch):
    store = Store(tmp_path, Limits(disk=1_000_000, upload=600_000))
    store.init()
    first = queued(store, "proxy")
    second = queued(store, "proxy")
    assert store.claim() == first
    assert store.claim() is None
    with store.db() as db:
        assert store.get(db, second, "owner")["status"] == "queued"
    store.fail(first, "worker")
    extra = tmp_path / "unmanaged"
    extra.write_bytes(bytes(500_000))
    store.reconcile()
    assert store.claim() is None
    extra.unlink()
    store.reconcile()
    assert store.claim() == second

    supervisor = Supervisor(store, "tests.server.fake")
    proc = Mock()
    proc.poll.return_value = None
    supervisor.active[second] = proc, time.monotonic()
    scan = Mock(wraps=store.usage)
    monkeypatch.setattr(store, "usage", scan)
    for _ in range(10):
        supervisor.tick()
    scan.assert_not_called()
    supervisor.next_scan = 0
    supervisor.tick()
    scan.assert_called_once()


def test_retry_terminal_write(tmp_path, monkeypatch):
    store = Store(tmp_path, Limits())
    store.init()
    jid = queued(store)
    assert store.claim() == jid
    supervisor = Supervisor(store, "tests.server.fake")
    supervisor.active[jid] = Mock(), time.monotonic()
    kill = Mock()
    monkeypatch.setattr(supervisor, "kill", kill)
    with monkeypatch.context() as patch:
        patch.setattr(store, "fail", Mock(side_effect=sqlite3.OperationalError("busy")))
        with pytest.raises(sqlite3.OperationalError):
            supervisor.tick()
    assert jid in supervisor.active
    supervisor.tick()
    kill.assert_called_once()
    assert not supervisor.active
    with store.db() as db:
        assert store.get(db, jid, "owner")["error"] == "worker"


@pytest.mark.parametrize("status", ["cancel", "running"])
def test_recover_overrun(tmp_path, status):
    store = Store(tmp_path, Limits())
    store.init()
    jid = queued(store)
    assert store.claim() == jid
    with store.db(True) as db:
        db.execute("UPDATE jobs SET status=?", (status,))
    (tmp_path / jid / "partial").write_bytes(bytes(100_000))
    store.recover()
    with store.db() as db:
        row = store.get(db, jid, "owner")
        assert row["error"] == "disk"
        assert row["reserved"] == 1
    assert not (tmp_path / jid / "partial").exists()
