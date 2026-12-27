"""A fresh address space per task releases all model memory on exit."""

import ctypes
import importlib
import json
import math
import os
import resource
import signal
import subprocess
import sys

from ..media import AUDIO_CODECS, CODECS
from .store import Limits, Problem, Store


def make_proxy(folder, limit):
    """Browser-only copy for validated videos the native player cannot decode."""
    temp = folder / "browser.tmp.mp4"
    command = [
        "prlimit",
        "--as=2147483648",
        "--cpu=240",
        f"--fsize={limit}",
        "--nofile=128",
        "--core=0",
        "--",
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-filter_threads",
        "2",
        "-max_alloc",
        "268435456",
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        "mov,matroska,webm,avi",
        "-codec_whitelist",
        CODECS + "," + AUDIO_CODECS,
        "-threads",
        "2",
        "-max_pixels",
        "33554432",
        "-i",
        "source",
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-vf",
        "fps=15,scale=960:960:force_original_aspect_ratio=decrease:force_divisible_by=2",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-crf",
        "25",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        temp.name,
    ]
    try:
        subprocess.run(
            command,
            cwd=folder,
            timeout=150,
            check=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        temp.replace(folder / "browser.mp4")
    except subprocess.TimeoutExpired:
        raise Problem("timeout")
    except (OSError, subprocess.CalledProcessError):
        raise Problem("video")
    finally:
        temp.unlink(missing_ok=True)


def execute(store, jid, api):
    folder = store.root / jid
    video = folder / "source"
    limits = store.limits
    with store.db() as db:
        row = db.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()

    def cancelled():
        with store.db() as db:
            return not db.execute(
                "SELECT 1 FROM jobs WHERE id=? AND status='running'", (jid,)
            ).fetchone()

    def progress(stage, done, total):
        if cancelled():
            raise api.Cancelled()
        if stage == "extract" and max(done, total) > limits.frames:
            raise Problem("frames")
        with store.db(True) as db:
            db.execute(
                "UPDATE jobs SET stage=?,done=?,total=? WHERE id=?",
                (stage, done, total, jid),
            )

    task = json.loads(row["task"])
    op = task["op"]
    settings = api.Settings.from_dict(task.get("settings", {}))
    engine = api.Engine(folder, settings, progress=progress, cancelled=cancelled)
    info = json.loads(row["info"])
    state = {}
    subjects = task.get("subjects", [])
    if op == "probe":
        info = engine.probe(video)
        w, h = info["width"], info["height"]
        if max(w, h) > limits.side or w * h > limits.pixels:
            raise Problem("resolution")
        if not all(
            math.isfinite(info[k]) and info[k] > 0
            for k in ("width", "height", "duration", "fps")
        ):
            raise Problem("video")
        status = "ready"
    elif op == "proxy":
        progress("proxy", 0, 1)
        make_proxy(folder, min(limits.upload, limits.disk))
        info["proxy"] = True
        status = "ready"
    elif op == "draft":
        state = engine.draft(video)
        if state["frames"]["count"] > limits.frames:
            raise Problem("frames")
        state.update(exports=[], checks=[], loops=[], loop_choice=0)
        status = "draft"
    else:
        if op == "edit":
            from PIL import Image

            frames = json.loads(row["state"])["frames"]
            mask = folder / "edit.png"
            Image.frombytes(
                "L",
                (frames["width"], frames["height"]),
                (folder / "edit.raw").read_bytes(),
            ).save(mask)
            engine.edit_mask(task["subject"], task["frame"], mask)
        if op == "points":
            engine.set_points(task["points"])
        state = (
            engine.finish(subjects) if op in ("finish", "points") else engine.repaint()
        )
        status = "done"
    size = store.size(folder)
    if size > row["reserved"]:
        raise Problem("disk")
    with store.db(True) as db:
        db.execute(
            """UPDATE jobs SET status=?,reserved=?,info=?,settings=?,state=?,selected=?,revision=revision+1
                      WHERE id=? AND status='running'""",
            (
                status,
                size,
                json.dumps(info),
                json.dumps(settings.to_dict()),
                json.dumps(state),
                json.dumps(subjects),
                jid,
            ),
        )


if __name__ == "__main__":
    _, root, jid, module, limits, parent = sys.argv
    if sys.platform == "linux":
        ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0)
        if os.getppid() != int(parent):
            sys.exit(1)
    store = Store(root, Limits(**json.loads(limits)))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    hard = resource.getrlimit(resource.RLIMIT_FSIZE)[1]
    soft = (
        store.limits.disk
        if hard == resource.RLIM_INFINITY
        else min(store.limits.disk, hard)
    )
    resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
    api = importlib.import_module(module)
    try:
        execute(store, jid, api)
    except Problem as exc:
        store.fail(jid, exc.code)
    except api.Cancelled:
        store.fail(jid, "cancelled")
    except api.EngineError as exc:
        with store.db() as db:
            row = db.execute("SELECT info FROM jobs WHERE id=?", (jid,)).fetchone()
        error = "video" if row and row["info"] == "{}" else "engine"
        store.fail(jid, exc.code if exc.code in {"no_subject", "timeout"} else error)
