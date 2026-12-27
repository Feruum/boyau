import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from boyau.server.app import create_app
from boyau.server.store import Limits


def login(client):
    client.cookies.clear()
    response = client.get("/api/session")
    assert "HttpOnly" in response.headers["set-cookie"]
    client.headers.update({"x-csrf-token": response.json()["csrf"], "x-rights": "1"})


@pytest.fixture
def app(tmp_path):
    return create_app(tmp_path, module="tests.server.fake")


@pytest.fixture
def client(app):
    with TestClient(app) as c:
        login(c)
        yield c


def upload(c, body=b"valid"):
    r = c.post("/api/jobs", content=body)
    assert r.status_code == 202, r.text
    return "/api/jobs/" + r.json()["id"]


def wait(c, url, status):
    for _ in range(150):
        data = c.get(url).json()
        if data.get("status") == status:
            return data
        time.sleep(0.05)
    pytest.fail(str(data))


def test_isolation_csrf(client):
    c = client
    assert c.get("/health").json()["ok"]
    for headers in [
        {"origin": "https://other"},
        {"x-csrf-token": "bad"},
        {"sec-fetch-site": "cross-site"},
    ]:
        assert c.post("/api/jobs", content=b"x", headers=headers).status_code == 403
    assert c.post("/api/jobs", headers={"x-rights": "0"}).status_code == 400
    url = upload(c)
    wait(c, url, "ready")
    token = c.cookies["boyau"]
    login(c)
    for method, suffix in [
        ("get", ""),
        ("delete", ""),
        ("post", "/cancel"),
        ("get", "/file/source/0"),
        ("put", "/mask/1/0"),
        ("put", "/background"),
        ("put", "/sound"),
    ]:
        assert c.request(method, url + suffix).status_code == 404
    c.cookies.clear()
    c.cookies.set("boyau", token + "a")
    assert c.get(url).status_code == 404


def test_flow_and_paths(client, tmp_path):
    c = client
    url = upload(c)
    wait(c, url, "ready")
    for patch in [
        {"end": 9},
        {"end": 5, "fps": 60},
        {"end": 1, "max_side": 2048},
        {"path": ".."},
        {"style": "../x"},
    ]:
        assert c.post(url, json={"op": "draft", "settings": patch}).status_code == 400
    assert c.post(url, json={"op": "draft", "settings": {"end": 1}}).status_code == 202
    wait(c, url, "draft")
    assert c.post(url, json={"op": "finish", "subjects": [-1]}).status_code == 400
    assert c.post(url, json={"op": "finish", "subjects": [1]}).status_code == 202
    wait(c, url, "done")
    for path in [
        "export/-1",
        "..%2f..%2fjobs.sqlite/0",
        "source/3",
        "mask/0?subject=-1",
        "frames/5",
    ]:
        assert c.get(url + "/file/" + path).status_code == 404
    r = c.get(url + "/file/export/7", headers={"Range": "bytes=0-2"})
    assert r.status_code == 206 and r.content == b"<ht"
    assert "attachment" in r.headers["content-disposition"]
    assert r.headers["x-content-type-options"] == "nosniff"
    assert c.put(url + "/mask/1/0", content=b"bad").status_code == 400
    assert c.put(url + "/mask/1/0", content=bytes(160 * 90)).status_code == 202
    wait(c, url, "done")
    assert c.get(url + "/file/mask/0?subject=1").status_code == 200
    assert c.delete(url).is_success
    assert c.get(url).status_code == 404
    time.sleep(0.6)
    assert not (tmp_path / url.split("/")[-1]).exists()


def test_limits(tmp_path):
    with TestClient(
        create_app(
            tmp_path,
            replace(Limits(), upload=6, session=1, ip=2),
            module="tests.server.fake",
        )
    ) as c:
        login(c)
        assert c.post("/api/jobs", content=b"1234567").status_code == 413
        assert c.post("/api/jobs", content=iter([b"123", b"4567"])).status_code == 413
        time.sleep(0.5)
        upload(c)
        assert c.post("/api/jobs", content=b"x").status_code == 429
        login(c)
        upload(c)
        login(c)
        assert c.post("/api/jobs", content=b"x").status_code == 429


def test_disk(tmp_path):
    with TestClient(
        create_app(tmp_path, Limits(disk=1), module="tests.server.fake")
    ) as c:
        login(c)
        assert c.post("/api/jobs", content=b"valid").status_code == 507


def test_bad_and_crash(client):
    for data in [b"garbage", b"#EXTM3U\nfile:///etc/passwd", b"crash"]:
        row = wait(client, upload(client, data), "failed")
        assert row["error"] == ("worker" if data == b"crash" else "video")


def test_queue_cancel(client):
    url = upload(client, b"slow")
    wait(client, url, "running")
    other = upload(client)
    assert client.get(other).json()["position"] == 1
    assert client.post(other + "/cancel").is_success
    wait(client, other, "cancelled")
    client.post(url + "/cancel")
    wait(client, url, "cancelled")
    wait(client, upload(client), "ready")


def test_restart_expire(tmp_path):
    app = create_app(tmp_path, module="tests.server.fake")
    store = app.state.store
    store.init()
    jid = store.create("owner", "ip", 5)
    with store.db(True) as db:
        db.execute("UPDATE jobs SET status='running'")
    with TestClient(app) as c:
        with store.db(True) as db:
            assert store.get(db, jid, "owner")["error"] == "restart"
            db.execute("UPDATE jobs SET expires=0")
        time.sleep(0.6)
        assert not (tmp_path / jid).exists()
        assert c.get("/health").is_success


def test_resolution_and_timeout(tmp_path):
    for key, limits, content in [
        ("resolution", Limits(side=100), b"valid"),
        ("timeout", Limits(timeout=1), b"slow"),
    ]:
        app = create_app(tmp_path / key, limits, module="tests.server.fake")
        with TestClient(app) as c:
            login(c)
            assert wait(c, upload(c, content), "failed")["error"] == key


def test_queue_across_restart(tmp_path):
    app = create_app(tmp_path, module="tests.server.fake")
    with TestClient(app) as c:
        login(c)
        cookie = c.cookies["boyau"]
        first = upload(c, b"slow")
        wait(c, first, "running")
        second = upload(c)
    with TestClient(create_app(tmp_path, module="tests.server.fake")) as c:
        c.cookies.set("boyau", cookie)
        assert c.get(first).json()["error"] == "restart"
        wait(c, second, "ready")


def test_actual_probe_proxy_and_expiry(tmp_path):

    # MJPEG in AVI is accepted by the engine but uncommon in HTML video.
    import cv2
    import numpy as np

    source = tmp_path / "input.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 5, (96, 64))
    for _ in range(5):
        writer.write(np.zeros((64, 96, 3), np.uint8))
    writer.release()
    app = create_app(tmp_path / "data")
    with TestClient(app) as c:
        login(c)
        url = upload(c, source.read_bytes())
        assert wait(c, url, "ready")["info"]["codec"] == "mjpeg"
        assert c.post(url, json={"op": "proxy"}).is_success
        assert wait(c, url, "ready")["info"]["proxy"]
        r = c.get(url + "/file/source/0", headers={"Range": "bytes=0-11"})
        assert r.status_code == 206 and r.content[4:8] == b"ftyp"
        with app.state.store.db(True) as db:
            db.execute("UPDATE jobs SET expires=0")
        assert c.get(url).status_code == 404
        assert c.get(url + "/file/source/0").status_code == 404


POINT = {"subject": 1, "frame": 2, "x": 0.5, "y": 0.25, "positive": True}


def draft(c):
    url = upload(c)
    wait(c, url, "ready")
    assert c.post(url, json={"op": "draft", "settings": {"end": 1}}).is_success
    wait(c, url, "draft")
    return url


def test_points(client):
    c = client
    url = draft(c)
    good = {"points": [POINT, POINT | {"positive": False}], "subjects": [1]}
    bad = [
        {},
        good | {"path": ".."},
        good | {"settings": []},
        good | {"settings": {"start": 1}},
        good | {"subjects": [2]},
        good | {"points": {}},
        good | {"points": [POINT] * 201},
        good | {"points": [POINT | {"extra": 1}]},
        good | {"points": [{k: v for k, v in POINT.items() if k != "x"}]},
    ]
    for key, values in {
        "subject": [2, True, "1"],
        "frame": [-1, 5, 1.0],
        "x": [-0.1, 1.1, "0", None, True],
        "y": [float("nan"), float("inf")],
        "positive": [1, "yes"],
    }.items():
        bad += [good | {"points": [POINT | {key: v}]} for v in values]
    for body in bad:
        r = c.put(
            url + "/points",
            content=json.dumps(body),
            headers={"content-type": "application/json"},
        )
        assert r.status_code == 400, body
    assert c.put(url + "/points", content=b" " * 32769).status_code == 413
    assert c.put(url + "/points", json=good, headers={"x-csrf-token": "x"}).status_code == 403
    assert c.put(url + "/points", json=good).status_code == 202
    state = wait(c, url, "done")["state"]
    assert state["points"] == good["points"] and state["tracker"] == "sam2"
    # A full set is larger than the limit of the other JSON routes.
    full = good | {"points": [POINT | {"x": 0.1234}] * 200}
    assert c.put(url + "/points", json=full).status_code == 202
    assert len(wait(c, url, "done")["state"]["points"]) == 200
    assert c.put(url + "/points", json=good | {"points": []}).status_code == 202
    assert wait(c, url, "done")["state"]["points"] == []
    login(c)
    assert c.put(url + "/points", json=good).status_code == 404


def test_progress_reports_device(client, monkeypatch):
    monkeypatch.setenv("FAKE_PACE", "0.6")
    url = draft(client)
    assert client.post(url, json={"op": "finish", "subjects": [1]}).is_success
    for _ in range(150):
        data = client.get(url).json()
        if (data.get("live") or {}).get("device"):
            break
        time.sleep(0.05)
    assert data["live"] == {"device": "cuda", "timing": {}, "fallback": False}
    assert client.put(url + "/points", json={"points": [], "subjects": [1]}).status_code == 409
    assert "live" not in wait(client, url, "done")


@pytest.mark.parametrize("edit", [False, True])
def test_cancel_repaint(client, monkeypatch, edit):
    url = draft(client)
    assert client.post(url, json={"op": "finish", "subjects": [1]}).is_success
    assert wait(client, url, "done")["state"]["exports"]
    monkeypatch.setenv("FAKE_REPAINT_DELAY", "20")
    if edit:
        assert client.put(url + "/mask/1/0", content=bytes(160 * 90)).is_success
    else:
        assert client.post(url, json={"op": "repaint"}).is_success
    assert wait(client, url, "running")["state"]["exports"] == []
    client.post(url + "/cancel")
    cancelled = wait(client, url, "cancelled")
    assert cancelled["selected"] == [1] and cancelled["state"]["exports"] == []
    assert client.get(url + "/file/export/0").status_code == 404


def test_tracker_and_warnings(client, monkeypatch):
    fields = {
        "tracker_available": False,
        "warnings": ["shot_change", "cuda_fallback"],
        "shot": {"start": 2, "end": 7, "cuts": [2]},
        "device": "mixed",
    }
    monkeypatch.setenv("FAKE_DRAFT", json.dumps(fields))
    url = draft(client)
    state = client.get(url).json()["state"]
    assert all(state[k] == v for k, v in fields.items())
    payload = {"points": [POINT], "subjects": [1]}
    assert client.put(url + "/points", json=payload).status_code == 400

    monkeypatch.setenv("FAKE_DRAFT", '{"tracker_available":true,"tracker":"none"}')
    monkeypatch.setenv("FAKE_TRACKER", "none")
    url = draft(client)
    assert client.put(url + "/points", json=payload).is_success
    state = wait(client, url, "done")["state"]
    assert state["points"] == [POINT] and state["points_applied"] is False


def test_overrun_isolated(tmp_path):
    app = create_app(tmp_path, Limits(disk=1_000_000, workers=2), module="tests.server.fake")
    with TestClient(app) as c:
        login(c)
        slow = upload(c, b"slow")
        wait(c, slow, "running")
        bad = upload(c, b"overrun")
        assert wait(c, bad, "failed")["error"] == "disk"
        folder = tmp_path / bad.split("/")[-1]
        assert not (folder / "partial.tmp").exists()
        assert (folder / "source").read_bytes() == b"overrun"
        wait(c, upload(c), "ready")
        assert c.get(slow).json()["status"] == "running"


def test_rejected_requests_do_not_scan(app, client, monkeypatch):
    store = app.state.store
    for _ in range(store.limits.session):
        upload(client)
    scans = []
    original = store.usage
    monkeypatch.setattr(store, "usage", lambda: scans.append(1) or original())
    assert client.post("/api/jobs", content=b"valid").status_code == 429
    assert client.put("/api/jobs/missing/mask/1/0").status_code == 404
    assert not scans


def test_look(client, monkeypatch, tmp_path):
    c = client
    url = draft(c)
    look = url + "/look"
    good = {
        "settings": {"brush": "flow", "texture": "felt", "outline": 0.5, "hold": 2},
        "subjects": [1],
        "frame": 4,
    }
    r = c.post(look, json=good)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "image/webp"
    assert r.content[:4] == b"RIFF" and r.content[8:12] == b"WEBP"
    assert r.headers["cache-control"] == "private, no-store"

    bad = [
        {},
        good | {"path": ".."},
        good | {"settings": []},
        good | {"settings": {"fps": 5}},
        good | {"settings": {"quality": "final"}},
        good | {"settings": {"brush": "oil"}},
        good | {"settings": {"hold": 4}},
        good | {"settings": {"texture_amount": 2}},
        good | {"settings": {"style": "../x"}},
    ]
    bad += [good | {"frame": v} for v in (-1, 5, 1.0, True, None)]
    bad += [good | {"subjects": v} for v in ([], [2], [1, 1], [True], "1")]
    for body in bad:
        assert c.post(look, json=body).status_code == 400, body
    assert c.post(look, content=b" " * 8193).status_code == 413
    assert c.post(look, json=good, headers={"x-csrf-token": "x"}).status_code == 403

    monkeypatch.setenv("FAKE_PREVIEW_FAIL", "1")
    r = c.post(look, json=good)
    assert r.status_code == 400 and r.json() == {"error": "settings"}
    monkeypatch.delenv("FAKE_PREVIEW_FAIL")

    (tmp_path / url.split("/")[-1] / "masks/draft/1/00004.png").unlink()
    r = c.post(look, json=good)
    assert r.status_code == 404 and r.json() == {"error": "missing"}

    login(c)
    assert c.post(look, json=good).status_code == 404


def test_look_one_at_a_time(client, monkeypatch):
    url = draft(client)
    monkeypatch.setenv("FAKE_PREVIEW_DELAY", "1")
    body = {"subjects": [1], "frame": 0}
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(client.post, url + "/look", json=body)
        time.sleep(0.4)
        r = client.post(url + "/look", json=body)
        assert r.status_code == 429 and r.json() == {"error": "busy_preview"}
        # The database stays usable while a preview runs.
        assert client.get(url).status_code == 200
        assert first.result().status_code == 200
    assert client.post(url + "/look", json=body).status_code == 200


def test_background(client, app, tmp_path):
    from io import BytesIO

    from PIL import Image

    url = draft(client)
    endpoint = url + "/background"
    assert client.post(url, json={"op": "finish", "subjects": [1]}).is_success
    wait(client, url, "done")
    body = {"op": "repaint", "settings": {"background": "photo", "shadow": 0.3}}
    assert client.post(url, json=body).status_code == 400
    assert (
        client.put(endpoint, content=b"x", headers={"x-csrf-token": ""}).status_code
        == 403
    )
    assert (
        client.put(
            endpoint, content=b"x", headers={"content-length": str(12 * 1024**2 + 1)}
        ).status_code
        == 413
    )
    folder = tmp_path / url.split("/")[-1]
    path = folder / "background.jpg"
    image = Image.new("RGB", (2400, 1200), "blue")
    exif = Image.Exif()
    exif[274] = 6
    exif[270] = "private"
    for fmt in ("WEBP", "JPEG", "PNG"):
        data = BytesIO()
        image.save(data, fmt, exif=exif)
        assert client.put(endpoint, content=data.getvalue()).is_success
        with Image.open(path) as stored:
            assert stored.format == "JPEG" and stored.size == (960, 1920)
            assert not stored.getexif()
    previous = path.read_bytes()
    pos = previous.index(b"\xff\xc0") + 5
    huge = previous[:pos] + b"\x20\x00" * 2 + previous[pos + 4 :]
    gif = BytesIO()
    image.thumbnail((20, 20))
    image.save(gif, "GIF")
    for invalid in (huge, b"not an image", gif.getvalue(), previous[:300]):
        assert client.put(endpoint, content=invalid).status_code == 400
        assert path.read_bytes() == previous
    store = app.state.store
    with store.db() as db:
        assert db.execute("SELECT reserved FROM jobs").fetchone()[0] == store.size(
            folder
        )
    budget = store.limits
    store.limits = replace(budget, disk=store.size(folder) + 1)
    assert client.put(endpoint, content=previous).status_code == 507
    store.limits = budget
    assert client.post(url, json=body).is_success
    assert client.put(endpoint, content=previous).status_code == 409
    state = wait(client, url, "done")
    assert state["settings"]["background"] == "photo"
    exports = state["state"]["exports"]
    i = next(i for i, f in enumerate(exports) if f["kind"] == "mp4")
    r = client.get(url + f"/file/export/{i}", headers={"Range": "bytes=0-2"})
    assert r.status_code == 206 and "video.mp4" in r.headers["content-disposition"]


def test_herd(client, app):
    url = draft(client)
    assert client.post(url, json={"op": "finish", "subjects": [1]}).is_success
    job = wait(client, url, "done")
    assert job["settings"]["herd"] == 1
    for patch in ({"herd": 13}, {"herd": True}, {"herd_spread": -0.1}):
        assert client.post(url, json={"op": "repaint", "settings": patch}).status_code == 400
    task = {"op": "repaint", "settings": {"herd": 12, "herd_spread": 0, "background": "#123456"}}
    assert client.post(url, json=task).is_success
    result = wait(client, url, "done")
    assert task["settings"].items() <= result["settings"].items()
    for i, item in enumerate(result["state"]["exports"]):
        r = client.get(url + f"/file/playback/{i}", headers={"Range": "bytes=0-2"})
        if item["kind"] in ("mp4", "webm"):
            assert r.status_code == 206
            assert r.headers["content-type"] == "video/" + item["kind"]
        else:
            assert r.status_code == 404
    space = app.state.store.workspace
    def needed(settings):
        return space(task | {"subjects": [1], "settings": settings}, job["state"], job["info"])

    assert needed(result["settings"]) > needed(job["settings"] | {"background": "#123456"})


def test_sound(client, app, tmp_path):
    import wave
    from io import BytesIO

    url = draft(client)
    endpoint = url + "/sound"
    body = {"op": "finish", "subjects": [1], "settings": {
        "background": "#123456", "aspect": "1:1", "sound": "file", "repeat": 3}}
    assert client.post(url, json=body).status_code == 400
    assert client.put(endpoint, content=b"x", headers={"x-csrf-token": ""}).status_code == 403
    assert client.put(endpoint, content=b"x", headers={
        "content-length": str(20 * 1024**2 + 1)}).status_code == 413
    folder = tmp_path / url.split("/")[-1]
    path = folder / "sound.m4a"
    data = BytesIO()
    with wave.open(data, "wb") as wav:
        wav.setparams((1, 1, 8000, 0, "NONE", ""))
        wav.writeframes(b"\x80" * 8000)
    assert client.put(endpoint, content=data.getvalue()).is_success
    previous = path.read_bytes()
    assert b"ftyp" in previous
    for bad in (b"#EXTM3U\nfile:///etc/passwd", b"invalid"):
        assert client.put(endpoint, content=bad).status_code == 400
        assert path.read_bytes() == previous
    store = app.state.store
    with store.db() as db:
        assert db.execute("SELECT reserved FROM jobs").fetchone()[0] == store.size(folder)
    budget = store.limits
    store.limits = replace(budget, disk=store.size(folder) + 1)
    assert client.put(endpoint, content=previous).status_code == 507
    store.limits = budget
    assert client.post(url, json=body).is_success
    assert client.put(endpoint, content=previous).status_code == 409
    assert wait(client, url, "done")["settings"]["sound"] == "file"
