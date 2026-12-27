import asyncio
import hashlib
import hmac
import importlib
import json
import os
import re
import secrets
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

import anyio
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .store import Limits, Problem, Store
from .supervisor import Supervisor

WEB = Path(__file__).resolve().parents[2] / "web"
COOKIE = "boyau"
MAX_POINTS = 200
# What the one-frame preview may change: nothing that needs new frames or masks.
LOOK_KEYS = frozenset(
    "style palette dab contrast saturation edge brush texture texture_amount "
    "outline ornament steady boil light hold".split()
)
CSP = (
    "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; "
    "font-src 'self'; form-action 'none'; img-src 'self' blob: data:; media-src 'self' blob:"
)


def length(request, limit):
    raw = request.headers.get("content-length")
    if raw is None:
        return limit
    if not re.fullmatch(r"[0-9]{1,15}", raw) or int(raw) > limit:
        raise Problem("size", 413)
    return int(raw)


async def stream(request, path, limit):
    size = 0
    async with asyncio.timeout(300):
        async with await anyio.open_file(path, "wb") as file:
            async for chunk in request.stream():
                size += len(chunk)
                if size > limit:
                    raise Problem("size", 413)
                await file.write(chunk)
    if not size:
        raise Problem("empty")
    return size


async def payload(request, limit=8192):
    length(request, limit)
    data = bytearray()
    async with asyncio.timeout(15):
        async for chunk in request.stream():
            if len(data) + len(chunk) > limit:
                raise Problem("size", 413)
            data.extend(chunk)
    try:
        obj = json.loads(data)
        if type(obj) is dict:
            return obj
    except (ValueError, RecursionError):
        pass
    raise Problem("settings")


def parse_task(api, row, obj, limits):
    op = obj.get("op")
    if obj == {"op": "proxy"} and row["info"] != "{}" and row["state"] == "{}":
        if json.loads(row["info"]).get("proxy"):
            raise Problem("settings")
        return json.dumps({"op": "proxy", "settings": json.loads(row["settings"])})
    patch = obj.get("settings", {})
    if (
        op not in ("draft", "finish", "repaint")
        or type(patch) is not dict
        or obj.keys() - {"op", "settings", "subjects"}
        or row["info"] == "{}"
    ):
        raise Problem("settings")
    cfg = json.loads(row["settings"])
    state = json.loads(row["state"])
    subjects = obj.get("subjects", json.loads(row["selected"]))
    if op == "draft":
        subjects = []
        patch["loop_choice"] = 0
    else:
        if patch.keys() & {"start", "end", "fps", "max_side"}:
            raise Problem("range")
        allowed = {s["id"] for s in state.get("subjects", [])}
        if (
            not isinstance(subjects, list)
            or not subjects
            or len(subjects) > len(allowed)
            or any(type(i) is not int or i not in allowed for i in subjects)
            or len(set(subjects)) != len(subjects)
        ):
            raise Problem("subject")
        if op == "repaint" and (
            subjects != json.loads(row["selected"]) or "quality" in patch
        ):
            raise Problem("settings")
    try:
        settings = api.Settings.from_dict(cfg | patch).to_dict()
        span = settings["end"] - settings["start"]
        if (
            settings["start"] < 0
            or settings["end"] > json.loads(row["info"])["duration"]
            or not 0 < span <= limits.seconds
            or not 0 < settings["max_side"] <= limits.working
        ):
            raise Problem("range")
        if not 0 < span * settings["fps"] <= limits.frames:
            raise Problem("frames")
        if settings["loop_choice"] and not 0 <= settings["loop_choice"] < len(
            state.get("loops", [])
        ):
            raise Problem("settings")
        return json.dumps(
            {"op": op, "settings": settings, "subjects": subjects}, allow_nan=False
        )
    except (
        api.EngineError,
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        AttributeError,
    ):
        raise Problem("settings")


def parse_points(api, row, obj, limits):
    """Clicks replace the earlier set and recompute the clip."""
    patch = obj.get("settings", {})
    points = obj.get("points")
    if obj.keys() - {"points", "subjects", "settings"} or type(patch) is not dict:
        raise Problem("settings")
    state = json.loads(row["state"])
    count = state.get("frames", {}).get("count", 0)
    known = {s["id"] for s in state.get("subjects", [])}
    if type(points) is not list or len(points) > MAX_POINTS:
        raise Problem("points")
    for p in points:
        if (
            type(p) is not dict
            or p.keys() != {"subject", "frame", "x", "y", "positive"}
            or type(p["subject"]) is not int
            or p["subject"] not in known
            or type(p["frame"]) is not int
            or not 0 <= p["frame"] < count
            or type(p["positive"]) is not bool
            # A range test also rejects NaN and infinity.
            or any(type(p[k]) not in (int, float) or not 0 <= p[k] <= 1 for k in "xy")
        ):
            raise Problem("points")
    task = json.loads(
        parse_task(
            api,
            row,
            {
                "op": "finish",
                "subjects": obj.get("subjects"),
                # The loops of the recomputed clip may differ from the old ones.
                "settings": patch | {"loop_choice": 0},
            },
            limits,
        )
    )
    if points and state.get("tracker_available") is False:
        raise Problem("points")
    return json.dumps(task | {"op": "points", "points": points})


def parse_look(api, row, obj):
    patch = obj.get("settings", {})
    if (
        obj.keys() - {"settings", "subjects", "frame"}
        or type(patch) is not dict
        or patch.keys() - LOOK_KEYS
    ):
        raise Problem("settings")
    state = json.loads(row["state"])
    known = {s["id"] for s in state.get("subjects", [])}
    subjects = obj.get("subjects")
    if (
        type(subjects) is not list
        or not subjects
        or len(subjects) > len(known)
        or any(type(i) is not int or i not in known for i in subjects)
        or len(set(subjects)) != len(subjects)
    ):
        raise Problem("subject")
    frame = obj.get("frame")
    if type(frame) is not int or not 0 <= frame < state.get("frames", {}).get("count", 0):
        raise Problem("settings")
    try:
        settings = api.Settings.from_dict(json.loads(row["settings"]) | patch)
    except (ValueError, TypeError, KeyError, OverflowError, AttributeError):
        raise Problem("settings")
    return settings, subjects, frame


def live(folder):
    """What the running engine has recorded so far: device and measured times."""
    try:
        state = json.loads((folder / "state.json").read_text())
        return {
            "device": state.get("device"),
            "timing": state.get("timing") or {},
            "fallback": "cuda_fallback" in state.get("warnings", []),
        }
    except (OSError, ValueError, AttributeError, TypeError):
        return None


def create_app(root=None, limits=None, module="boyau.engine", presets=None):
    limits = limits or Limits.load()
    store = Store(root or os.getenv("BOYAU_DATA", "data"), limits)
    supervisor = Supervisor(store, module)

    @asynccontextmanager
    async def lifespan(app):
        app.state.key = store.init()
        supervisor.start()
        try:
            yield
        finally:
            supervisor.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.store = store
    # A preview is heavy and outside the job queue: never more than one.
    previewing = threading.Lock()
    uploads = asyncio.Semaphore(1)

    def sign(value):
        return hmac.digest(app.state.key, value.encode(), hashlib.sha256).hex()

    @app.exception_handler(Problem)
    async def problem(request, exc):
        return JSONResponse({"error": exc.code}, exc.status)

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse({"error": "invalid"}, 400)

    @app.middleware("http")
    async def protect(request, call_next):
        raw = request.cookies.get(COOKIE, "")
        sid, _, sig = raw.partition(".")
        valid = bool(
            re.fullmatch("[a-f0-9]{64}", sid)
            and hmac.compare_digest(sig.encode(), sign("session" + sid).encode())
        )
        if not valid:
            sid = secrets.token_hex(32)
        request.state.owner = sign("owner" + sid)
        request.state.csrf = sign("csrf" + sid)
        origin = request.headers.get("origin")
        if request.method not in ("GET", "HEAD") and (
            not valid
            or (origin and origin != str(request.base_url).rstrip("/"))
            or request.headers.get("sec-fetch-site", "same-origin") != "same-origin"
            or not hmac.compare_digest(
                request.headers.get("x-csrf-token", "").encode(),
                request.state.csrf.encode(),
            )
        ):
            response = JSONResponse({"error": "csrf"}, 403)
        else:
            try:
                response = await call_next(request)
            except TimeoutError:
                response = JSONResponse({"error": "timeout"}, 408)
            except Exception:  # noqa: BLE001 - keep internal exceptions private
                response = JSONResponse({"error": "internal"}, 500)
        if request.url.path == "/api/session" and request.method == "GET":
            response.set_cookie(
                COOKIE,
                sid + "." + sign("session" + sid),
                max_age=limits.ttl + 3600,
                httponly=True,
                secure=request.url.scheme == "https",
                samesite="strict",
            )
        response.headers.update(
            {
                "Content-Security-Policy": CSP,
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "X-Frame-Options": "DENY",
                "Cross-Origin-Resource-Policy": "same-origin",
                "Cache-Control": "private, no-store",
                "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
            }
        )
        return response

    @app.get("/health")
    def health():
        with store.db() as db:
            db.execute("SELECT 1 FROM jobs LIMIT 1")
        ok = (
            supervisor.thread.is_alive()
            and time.monotonic() - supervisor.heartbeat < 30
        )
        return JSONResponse({"ok": ok}, 200 if ok else 503)

    @app.get("/api/session")
    def session(request: Request):
        labels = presets
        if labels is None:
            from boyau.presets import PRESETS

            labels = PRESETS
        return {"csrf": request.state.csrf, "limits": asdict(limits), "presets": labels}

    @app.post("/api/jobs", status_code=202)
    async def upload(request: Request):
        if request.headers.get("x-rights") != "1":
            raise Problem("rights")
        size = length(request, limits.upload)
        ip = sign("ip" + (request.client.host if request.client else "unknown"))
        jid = await run_in_threadpool(store.create, request.state.owner, ip, size)
        try:
            await stream(request, store.root / jid / "source", size)
            with store.db(True) as db:
                store.get(db, jid, request.state.owner)
                store.enqueue(db, jid, '{"op":"probe"}')
        except BaseException:
            with store.db(True) as db:
                db.execute("UPDATE jobs SET status='delete' WHERE id=?", (jid,))
            raise
        return {"id": jid}

    @app.get("/api/jobs/{jid}")
    def job(request: Request, jid: str):
        with store.db() as db:
            row = store.get(db, jid, request.state.owner)
            result = {
                k: row[k]
                for k in (
                    "id",
                    "expires",
                    "status",
                    "stage",
                    "done",
                    "total",
                    "error",
                    "revision",
                )
            }
            for key in ("settings", "state", "info", "selected"):
                result[key] = json.loads(row[key])
            result["op"] = json.loads(row["task"]).get("op")
            if row["status"] == "running":
                result["live"] = live(store.root / row["id"])
            for export in result["state"].get("exports", []):
                export.pop("path", None)
            if row["status"] == "queued":
                if result["op"] in ("repaint", "edit"):
                    result["state"]["exports"] = []
                result["position"] = db.execute(
                    "SELECT count(*) FROM jobs WHERE status='queued' AND queued<=?",
                    (row["queued"],),
                ).fetchone()[0]
            return result

    @app.post("/api/jobs/{jid}", status_code=202)
    async def submit(request: Request, jid: str):
        obj = await payload(request)
        api = await run_in_threadpool(importlib.import_module, module)
        with store.db(True) as db:
            row = store.get(db, jid, request.state.owner)
            store.idle(row)
            task = parse_task(api, row, obj, limits)
            settings = json.loads(task)["settings"]
            if settings.get("background") and settings.get("sound") == "file" and not (
                store.root / jid / "sound.m4a"
            ).is_file():
                raise Problem("sound")
            if settings.get("background") == "photo" and not (
                store.root / jid / "background.jpg"
            ).is_file():
                raise Problem("background")
            store.enqueue(db, row["id"], task)
        return {"id": jid}

    @app.put("/api/jobs/{jid}/points", status_code=202)
    async def points(request: Request, jid: str):
        obj = await payload(request, 32768)
        api = await run_in_threadpool(importlib.import_module, module)
        with store.db(True) as db:
            row = store.get(db, jid, request.state.owner)
            store.idle(row)
            store.enqueue(db, row["id"], parse_points(api, row, obj, limits))
        return {"id": jid}

    @app.post("/api/jobs/{jid}/look")
    async def look(request: Request, jid: str):
        obj = await payload(request)
        api = await run_in_threadpool(importlib.import_module, module)
        with store.db() as db:
            row = store.get(db, jid, request.state.owner)
            store.idle(row)
        settings, subjects, frame = parse_look(api, row, obj)
        if not previewing.acquire(blocking=False):
            raise Problem("busy_preview", 429)

        def work():
            # Released here: the painting goes on even if the visitor has left.
            try:
                return api.preview(store.root / row["id"], settings, subjects, frame)
            finally:
                previewing.release()

        try:
            data = await run_in_threadpool(work)
        except api.EngineError as exc:
            if exc.code == "missing":
                raise Problem("missing", 404)
            raise Problem("settings")
        except OSError:
            raise Problem("missing", 404)
        return Response(data, media_type="image/webp")

    @app.post("/api/jobs/{jid}/cancel")
    def cancel(request: Request, jid: str):
        with store.db(True) as db:
            row = store.get(db, jid, request.state.owner)
            if row["status"] in ("queued", "running"):
                db.execute(
                    "UPDATE jobs SET status=? WHERE id=?",
                    ("cancelled" if row["status"] == "queued" else "cancel", jid),
                )
        return {"id": jid}

    @app.delete("/api/jobs/{jid}")
    def delete(request: Request, jid: str):
        with store.db(True) as db:
            store.get(db, jid, request.state.owner)
            db.execute("UPDATE jobs SET status='delete' WHERE id=?", (jid,))
        return {"deleted": True}

    @app.put("/api/jobs/{jid}/background")
    async def background(request: Request, jid: str):
        from boyau.background import LIMIT, normalize

        return await asset(request, jid, "background.jpg", LIMIT, normalize)

    @app.put("/api/jobs/{jid}/sound")
    async def sound(request: Request, jid: str):
        from boyau.sound import LIMIT, STAGING, normalize

        return await asset(request, jid, "sound.m4a", LIMIT,
                           lambda path: normalize(path, path.parent), STAGING)

    async def asset(request, jid, name, limit, normalize, staging=0):
        from boyau.media import EngineError
        from boyau.storage import atomic

        with store.db(True) as db:
            row = store.get(db, jid, request.state.owner)
            store.idle(row)
            size = length(request, limit)
            store.reserve(db, size + staging)
            db.execute(
                "UPDATE jobs SET status='editing',reserved=reserved+? WHERE id=?", (size + staging, jid)
            )
        folder = store.root / row["id"]
        raw = folder / (name + ".raw")
        try:
            await stream(request, raw, size)
            async with uploads:
                data = await run_in_threadpool(normalize, raw)
            raw.unlink()
            with store.db(True) as db:
                store.get(db, jid, request.state.owner)
                store.reserve(db, max(0, len(data) - size - staging))
                atomic(folder / name, data)
        except EngineError as exc:
            raise Problem(exc.code)
        finally:
            raw.unlink(missing_ok=True)
            with store.db(True) as db:
                db.execute(
                    "UPDATE jobs SET status=?,reserved=? WHERE id=? AND status='editing'",
                    (row["status"], store.size(folder), jid),
                )
        return {"id": jid}

    @app.put("/api/jobs/{jid}/mask/{subject}/{frame}", status_code=202)
    async def edit(request: Request, jid: str, subject: int, frame: int):
        with store.db(True) as db:
            row = store.get(db, jid, request.state.owner)
            store.idle(row)
            frames = json.loads(row["state"]).get("frames", {})
            subjects = json.loads(row["selected"])
            if subject not in subjects or not 0 <= frame < frames.get("count", 0):
                raise Problem("subject")
            size = frames["width"] * frames["height"]
            length(request, size)
            store.reserve(db, size)
            db.execute(
                "UPDATE jobs SET status='editing',reserved=reserved+? WHERE id=?", (size, jid)
            )
        try:
            if await stream(request, store.root / row["id"] / "edit.raw", size) != size:
                raise Problem("size")
            with store.db(True) as db:
                store.get(db, jid, request.state.owner)
                store.enqueue(
                    db,
                    jid,
                    json.dumps(
                        {
                            "op": "edit",
                            "subjects": subjects,
                            "subject": subject,
                            "frame": frame,
                            "settings": json.loads(row["settings"]),
                        }
                    ),
                )
        except BaseException:
            store.fail(jid, "size", expected="editing")
            raise
        return {"id": jid}

    @app.get("/api/jobs/{jid}/file/{kind}/{index}")
    def file(request: Request, jid: str, kind: str, index: int, subject: int = 0):
        with store.db() as db:
            row = store.get(db, jid, request.state.owner)
        folder = store.root / row["id"]
        state = json.loads(row["state"])
        name = None
        media = None
        if kind != "source":
            store.idle(row)
        if kind == "source" and index == 0 and row["info"] != "{}":
            info = json.loads(row["info"])
            path = folder / ("browser.mp4" if info.get("proxy") else "source")
            if path.is_symlink() or not path.is_file():
                raise Problem("missing", 404)
            with path.open("rb") as source:
                media = (
                    "video/webm"
                    if source.read(4) == bytes.fromhex("1a45dfa3")
                    else "video/mp4"
                )
        elif kind == "backdrop" and index == 0 and json.loads(row["settings"]).get("background") == "photo":
            path = folder / "backdrop.png"
        elif kind in ("export", "playback") and 0 <= index < len(state.get("exports", [])):
            path = (folder / state["exports"][index]["path"]).resolve()
            if not path.is_relative_to(folder / "export"):
                raise Problem("missing", 404)
            if kind == "playback":
                media = {"video.mp4": "video/mp4", "animation.webm": "video/webm"}.get(path.name)
                if not media:
                    raise Problem("missing", 404)
            else:
                name, media = path.name, "application/octet-stream"
        elif 0 <= index < state.get("frames", {}).get("count", 0):
            if kind in ("frames", "preview"):
                path = folder / kind / f"{index:05}.jpg"
            elif kind in ("mask", "draft", "painted") and subject in [
                s["id"] for s in state["subjects"]
            ]:
                suffix = Path(str(subject)) / f"{index:05}.png"
                path = folder / "painted" / suffix
                if kind != "painted":
                    for layer in (
                        ("edited", "final", "draft") if kind == "mask" else ("draft",)
                    ):
                        path = folder / "masks" / layer / suffix
                        if path.exists():
                            break
            else:
                raise Problem("missing", 404)
        else:
            raise Problem("missing", 404)
        if not path.resolve().is_relative_to(folder) or not path.is_file():
            raise Problem("missing", 404)
        return FileResponse(path, media_type=media, filename=name)

    app.mount("/", StaticFiles(directory=WEB, html=True))
    return app
