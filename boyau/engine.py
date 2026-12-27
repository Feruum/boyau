"""One writer per job. Completed stages and expensive frame results survive restarts."""

import math
import os
import shutil
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from functools import partial, wraps
from io import BytesIO
from itertools import islice
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image

from . import device, follow, loops, masks, media, motion, paint, quality, tracker
from .background import signature
from .export import export
from .media import Cancelled, EngineError
from .models import FINAL, GENERAL, HUMAN, Model
from .settings import Settings
from .storage import digest, file, key, load, read, save, write
from .temporal import Clip

__all__ = ["Cancelled", "Engine", "EngineError", "Settings", "preview"]
EFFECTS = (
    "brush",
    "texture",
    "texture_amount",
    "outline",
    "steady",
    "boil",
    "light",
    "ornament",
)
STAGES = ("extract", "draft", "subjects", "final", "check", "loop", "paint", "export")


def safe(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (Cancelled, EngineError):
            raise
        except Exception as exc:
            raise EngineError("processing", "Could not process this job.") from exc

    return wrapper


def draw(clip, i, sid, mask, cfg, levels, alone=False):
    """One painted frame, with what its effects need from the rest of the clip.
    Alone, for a preview, it skips what has to be followed from the first frame."""
    place = paint.Place(phase=i)
    if cfg.ornament or cfg.texture != "none" or cfg.brush == "watercolor":
        centers, place.size = clip.centers(sid)
        place.center = centers[i]
    if cfg.brush == "strokes" and not alone:
        place.seeds = clip.seeds(sid)[i]
    if cfg.ornament and not alone:
        place.drift = clip.drifts(sid)[i]
    return paint.paint(clip.steady(i, cfg.steady), mask, cfg, levels, place)


@safe
def preview(root, settings, subjects, frame):
    """One frame as the paint stage would draw it, WebP with alpha. Changes nothing."""
    root = Path(root)
    n = load(root / "state.json", {}).get("frames", {}).get("count", 0)
    if not 0 <= frame < n:
        raise EngineError("missing", "Missing frame.")

    def mask(i, sid):
        for layer in ("edited", "final", "draft"):
            path = file(root, "masks/" + layer, i, sid)
            if path.exists():
                return read(path)
        raise EngineError("missing", "Missing mask.")

    clip = Clip(n, lambda i: read(file(root, "frames", i)), mask, settings.dab)
    known = load(root / "engine.json", {}).get("levels", {})
    canvas = None
    for sid in subjects:
        levels = known.get(str(sid))
        if not levels or len(levels) < 3:
            # Before processing there are only draft masks: a few frames are enough.
            hist = np.zeros(256)
            for i in {round(k * (n - 1) / 7) for k in range(8)}:
                gray = cv2.cvtColor(clip.image(i), cv2.COLOR_BGR2GRAY)
                inner = np.uint8(mask(i, sid) > 180)
                hist += cv2.calcHist([gray], [0], inner, [256], [0, 256]).ravel()
            levels = paint.levels(hist)
        painted = draw(clip, frame, sid, mask(frame, sid), settings, levels, alone=True)
        layer = Image.fromarray(cv2.cvtColor(painted, cv2.COLOR_BGRA2RGBA))
        if canvas is None:
            canvas = layer
        else:
            canvas.alpha_composite(layer)
    canvas.thumbnail((960, 960))
    out = BytesIO()
    canvas.save(out, "WEBP", quality=88, method=2)
    return out.getvalue()


def check_points(points, subjects, count):
    """Strict form of the visitor's clicks, see docs/CONTRACT.md."""
    fields = {"subject", "frame", "x", "y", "positive"}
    if not isinstance(points, list) or len(points) > 200:
        raise EngineError("points", "Invalid clicks.")
    for p in points:
        if (
            not isinstance(p, dict)
            or p.keys() != fields
            or type(p["subject"]) is not int
            or p["subject"] not in subjects
            or type(p["frame"]) is not int
            or not 0 <= p["frame"] < count
            or type(p["positive"]) is not bool
            or any(
                type(p[k]) not in (int, float)
                or not math.isfinite(p[k])
                or not 0 <= p[k] <= 1
                for k in "xy"
            )
        ):
            raise EngineError("points", "Invalid clicks.")
    return [dict(p) for p in points]


def dropped_part(mask, candidate, support):
    """True when a recut removes a part that other sources agree on."""
    lost = (mask > 95) & (candidate < 60) & (support > 127)
    minimum = max(12, 0.004 * cv2.countNonZero((mask > 95).astype(np.uint8)))
    # Only a one-pixel opening: a horn or a leg is thin.
    return bool(follow.regions(lost, minimum, radius=1))


def missing_core(mask, seed):
    core = seed > 200
    return core.any() and np.count_nonzero(
        (mask < 80) & core
    ) > 0.17 * np.count_nonzero(core)


class Engine:
    def __init__(
        self, job_dir: Path, settings: Settings, progress=None, cancelled=None
    ):
        self.root = Path(job_dir)
        self.root.mkdir(exist_ok=True, parents=True)
        self.mode = device.requested()
        self.cfg = Settings.from_dict(settings.to_dict())
        self.progress = progress or (lambda stage, done, total: None)
        self.cancelled = cancelled or (lambda: False)
        self.manifest = self.root / "engine.json"
        self.cache = load(self.manifest, {})
        self.data = self.state()
        cv2.setNumThreads(2)

    def state(self):
        return load(
            self.root / "state.json",
            {
                "device": None,
                "stage": "",
                "frames": {},
                "subjects": [],
                "checks": [],
                "loops": [],
                "loop_choice": 0,
                "exports": [],
                "warnings": [],
                "points": [],
                "points_applied": True,
                "tracker_available": False,
                "timing": {},
            },
        )

    def record_device(self, actual, fallback):
        previous = self.data.get("device")
        self.data["device"] = actual if previous in (None, actual) else "mixed"
        if fallback and "cuda_fallback" not in self.data["warnings"]:
            self.data["warnings"].append("cuda_fallback")
        save(self.root / "state.json", self.data)

    def model(self, name):
        model = Model(name)
        model.report = self.record_device
        if "cuda_fallback" in self.data["warnings"] and self.mode == "auto":
            model.mode = "cpu"
        return model

    @contextmanager
    def timed(self, stage):
        start = time.monotonic()
        yield
        self.data.setdefault("timing", {})[stage] = round(time.monotonic() - start, 2)
        save(self.root / "state.json", self.data)

    def guard(self):
        if self.cancelled():
            raise Cancelled()

    def report(self, stage, i, n):
        self.guard()
        self.progress(stage, i, n)

    def commit(self, stage, signature, **values):
        self.data.update(stage=stage, **values)
        save(self.root / "state.json", self.data)
        self.cache[stage] = signature
        save(self.manifest, self.cache)

    def begin(self, stage, signature):
        self.guard()
        if self.cache.get(stage) == signature:
            return False
        for later in STAGES[STAGES.index(stage) :]:
            self.cache.pop(later, None)
        save(self.manifest, self.cache)
        return True

    @property
    def n(self):
        return self.data["frames"]["count"]

    def path(self, stage, i, sid=None):
        return file(self.root, stage, i, sid)

    def image(self, i):
        return read(self.path("frames", i))

    def mask(self, stage, i, sid):
        return read(self.path("masks/" + stage, i, sid))

    @safe
    def probe(self, video):
        return media.probe(video)

    def extract(self, video):
        c = self.cfg
        sig = key(["shots-v1", digest(video), c.start, c.end, c.fps, c.max_side])
        if not self.manifest.exists() and any(
            (self.root / name).exists()
            for name in (
                "frames",
                "raw",
                "masks",
                "painted",
                "export",
                "movement",
                "preview",
            )
        ):
            raise EngineError("output", "Choose an empty job directory.")
        if not self.begin("extract", sig):
            return
        self.report("extract", 0, 1)
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            folder = Path(tmp)
            media.extract(video, folder, c, self.cancelled)
            n = len(list(folder.glob("*.jpg")))
            if not n:
                raise EngineError("empty", "No frames in range.")
            start, end, cuts = media.longest_shot(folder, n, self.guard)
            n = end - start
            h, w = read(folder / "00000.jpg").shape[:2]
            for name in (
                "frames",
                "raw",
                "preview",
                "masks",
                "painted",
                "export",
                "movement",
            ):
                old = self.root / name
                if old.exists():
                    if name == "masks" and (old / "edited").exists():
                        (old / "edited").rename(
                            self.root / ("previous-edits-" + uuid4().hex)
                        )
                    shutil.rmtree(old)
            folder.rename(self.root / "frames")
        self.cache = {}
        for i in range(n):
            self.report("extract", i, n)
            im = self.image(i)
            scale = min(1, 480 / max(h, w))
            write(
                self.path("preview", i),
                cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
            )
        self.commit(
            "extract",
            sig,
            frames={"count": n, "width": w, "height": h, "fps": c.fps},
            subjects=[],
            checks=[],
            loops=[],
            exports=[],
            device=None,
            shot={"start": start, "end": end, "cuts": cuts},
            warnings=["shot_change"] if cuts else [],
            loop_choice=0,
            points=[],
            timing={},
        )
        self.report("extract", n, n)

    @safe
    def draft(self, video):
        sig = self.cache.get("extract")
        start = time.monotonic()
        self.extract(Path(video))
        # Server jobs carry their own source. CLI jobs reference the input in place.
        if Path(video).resolve() != (self.root / "source").resolve():
            self.cache["video"] = str(Path(video).resolve())
        else:
            self.cache.pop("video", None)
        if self.cache["extract"] != sig:
            self.data.setdefault("timing", {})["extract"] = round(
                time.monotonic() - start, 2
            )
        sig = key([self.cache["extract"], GENERAL, HUMAN])
        start = time.monotonic()
        if self.begin("draft", sig):
            for j, name in enumerate((HUMAN, GENERAL)):
                model = None
                for i in range(self.n):
                    self.report("draft", j * self.n + i, 2 * self.n)
                    path = self.path("raw", i, name)
                    if not path.exists():
                        model = model or self.model(name)
                        write(path, model(self.image(i)))
                del model
            self.data.setdefault("timing", {})["draft"] = round(
                time.monotonic() - start, 2
            )
            self.commit("draft", sig)
            self.report("draft", 2 * self.n, 2 * self.n)
        sig = key([sig, "association-v1"])
        start = time.monotonic()
        if self.begin("subjects", sig):
            tracks = []
            found = []
            for i in range(self.n):
                self.report("subjects", i, self.n)
                g, h = [read(self.path("raw", i, name)) for name in (GENERAL, HUMAN)]
                parts = masks.associate(tracks, i, self.image(i), masks.fuse(g, h))
                for sid, m in parts.items():
                    write(self.path("masks/draft", i, sid), m)
                found.append(set(parts))
            keep = [t for t in tracks if t.count >= max(1, self.n * 0.1)]
            if not keep:
                raise EngineError("no_subject", "No stable subject found.")
            keep = sorted(keep, key=lambda t: -t.mass)[:8]
            keep.sort(key=lambda t: t.id)
            blank = np.zeros(self.image(0).shape[:2], np.uint8)
            for t in keep:
                for i, seen in enumerate(found):
                    if t.id not in seen:
                        write(self.path("masks/draft", i, t.id), blank)
            self.data.setdefault("timing", {})["subjects"] = round(
                time.monotonic() - start, 2
            )
            self.commit(
                "subjects",
                sig,
                subjects=[t.summary(self.n) for t in keep],
                points=[],
            )
            self.cache["used_points"] = []
            self.report("subjects", self.n, self.n)
        self.data["tracker_available"] = bool(tracker.available(self.mode))
        self.data["points_applied"] = self.cache.get("used_points", []) == (
            self.data.get("points", [])
        )
        save(self.root / "state.json", self.data)
        return self.state()

    def other(self, i, sid):
        other = None
        for entry in self.data["subjects"]:
            if entry["id"] != sid:
                m = self.mask("draft", i, entry["id"])
                other = m if other is None else cv2.max(m, other)
        return other

    def cut_inputs(self, sid, i, sig):
        start = time.monotonic()
        path = self.path("masks/base", i, sid)
        stamp = path.with_suffix(".json")
        cached = load(stamp, {})
        if cached.get("key") == sig and path.exists():
            inputs = None
        else:
            seed = self.mask("draft", i, sid)
            image = other = None
            if self.cfg.quality == "final":
                if not seed.any():
                    for k in (i - 1, i + 1):
                        if 0 <= k < self.n:
                            seed = self.mask("draft", k, sid)
                            if seed.any():
                                break
                image = self.image(i)
                other = self.other(i, sid)
            inputs = seed, image, other
        return path, stamp, cached, inputs, time.monotonic() - start

    def finalize(self, ids, sig, total):
        start = time.monotonic()
        timing = self.data.setdefault("timing", {})
        for k in list(timing):
            if k.startswith("final_"):
                del timing[k]
        counts = self.data["final_counts"] = {}
        model = None
        boxes = {}
        io = 0
        tasks = iter((sid, i) for sid in ids for i in range(self.n))
        with ThreadPoolExecutor(1) as pool:
            current = next(tasks)
            pending = pool.submit(self.cut_inputs, *current, sig)
            for index in range(len(ids) * self.n):
                self.report("final", index, total)
                sid, i = current
                path, stamp, cached, inputs, elapsed = pending.result()
                io += elapsed
                current = next(tasks, None)
                if current:
                    pending = pool.submit(self.cut_inputs, *current, sig)
                token = f"{sid}/{i}"
                if inputs is None:
                    boxes[token] = cached["box"]
                    continue
                seed, image, other = inputs
                mask, box = seed, None
                if image is not None:
                    model = model or self.model(FINAL)
                    for label, padding in (
                        ("first", 0.24),
                        ("wide", 0.52),
                        ("full", math.inf),
                    ):
                        self.guard()
                        before = time.monotonic()
                        mask, box = masks.recut(model, image, seed, padding, other)
                        k = "final_" + label
                        timing[k] = timing.get(k, 0) + time.monotonic() - before
                        counts[label] = counts.get(label, 0) + 1
                        if not masks.touches(mask, box):
                            break
                before = time.monotonic()
                stamp.unlink(missing_ok=True)
                write(path, mask)
                boxes[token] = box
                save(stamp, {"key": sig, "box": box})
                io += time.monotonic() - before
        for metric in ("start", "load", "infer"):
            timing["final_cut_" + metric] = getattr(model, metric, 0)
        del model
        timing["final_cut_io"] = io
        timing["final_cut"] = time.monotonic() - start
        for k in timing:
            if k.startswith("final_"):
                timing[k] = round(timing[k], 4)
        self.cache.update(selected=ids, boxes=boxes)

    def follow(self, ids, sig, names):
        start = time.monotonic()
        timing = self.data["timing"]
        counts = self.data["final_counts"]
        with tracker.session(timing, counts):
            tracked = self.track_heroes(ids, sig, names)
        timing["final_track"] = round(time.monotonic() - start, 4)
        if "final_track_read" in timing:
            timing["final_track_read"] = round(timing["final_track_read"], 4)
        return tracked

    def track_heroes(self, ids, sig, names):
        """Track every chosen hero with memory. False when no tracker could run."""
        n = self.n
        frames = self.data["frames"]
        shape = frames["height"], frames["width"]
        for j, sid in enumerate(ids):
            folder = self.path("masks/track", 0, sid).parent
            folder.mkdir(parents=True, exist_ok=True)
            clicks = [p for p in self.data.get("points", []) if p["subject"] == sid]
            token = key([sig, sid, names, clicks, "track-v2"])
            stamp = folder / "stamp.json"
            if load(stamp, {}).get("key") == token and all(
                self.path("masks/track", i, sid).exists() for i in range(n)
            ):
                continue
            shutil.rmtree(folder)
            folder.mkdir()

            def fetch(layer, i, sid=sid):
                self.guard()
                start = time.monotonic()
                mask = (
                    self.other(i, sid) if layer == "other" else self.mask(layer, i, sid)
                )
                timing = self.data["timing"]
                k = "final_track_read"
                timing[k] = timing.get(k, 0) + time.monotonic() - start
                return mask

            base = partial(fetch, "base")
            draft = partial(fetch, "draft")
            others = partial(fetch, "other")
            scores = follow.reliability(n, base, draft, others)
            chosen = follow.seeds(scores)
            if not any(scores):
                chosen = [max(range(n), key=lambda i: follow.area(base(i)))]
            boxes = []
            for i in range(n):
                trusted = base(i) if scores[i] > 0.4 else draft(i)
                boxes.append(cv2.boundingRect((trusted > 127).astype(np.uint8)))
            points = [
                (
                    p["frame"],
                    min(frames["width"] - 1, p["x"] * frames["width"]),
                    min(frames["height"] - 1, p["y"] * frames["height"]),
                    int(p["positive"]),
                )
                for p in clicks
            ]
            job = {
                "frames": [str(self.path("frames", i).resolve()) for i in range(n)],
                "boxes": follow.crops(
                    shape, boxes, points, [i for i in range(n) if scores[i] > 0.4]
                ),
                "size": [frames["width"], frames["height"]],
                "out": str(folder.resolve()),
                "clicks": [
                    {"frame": f, "points": [p[1:] for p in points if p[0] == f]}
                    for f in sorted({p[0] for p in points})
                ],
            }

            reported = 0

            def progress(i, total, j=j):
                nonlocal reported
                if i > reported:
                    reported = i
                    self.report("final", n * (len(ids) + j) + i, 2 * n * len(ids))

            def run(
                seeds, base=base, sid=sid, job=job, progress=progress, others=others
            ):
                job["prompts"] = [
                    follow.prompt(i, base(i), others(i)) for i in seeds
                ]
                for name in names:
                    done = tracker.track(
                        {**job, "model": name},
                        self.cancelled,
                        progress,
                    )
                    self.guard()
                    if done and all(
                        self.path("masks/track", i, sid).exists() for i in range(n)
                    ):
                        self.record_device("cuda", False)
                        return True
                return False

            chosen = [i for i in chosen if follow.area(base(i))]
            if not chosen or not run(chosen):
                return False
            tracked = partial(fetch, "track")
            if any(follow.clipped(tracked(i), job["boxes"][i]) for i in range(n)):
                job["boxes"] = [[0, 0, frames["width"], frames["height"]]] * n
                if not run(chosen):
                    return False
            extra = [
                i for i in follow.doubtful(n, tracked, base, scores) if i not in chosen
            ]
            if extra and not run([*chosen, *extra]):
                return False
            save(stamp, {"key": token, "seeds": [*chosen, *extra]})
        return True

    def check_tracked(self, ids, sig):
        n = self.n
        total = 3 * n * len(ids)
        checks = [None] * (n * len(ids))
        sizes = {sid: [] for sid in ids}
        for j, sid in enumerate(ids):
            for i in range(n):
                self.report("check", j * n + i, total)
                prob = self.mask("track", i, sid)
                height, width = prob.shape
                clicks = [
                    (
                        min(width - 1, int(c["x"] * width)),
                        min(height - 1, int(c["y"] * height)),
                        c["positive"],
                    )
                    for c in self.data.get("points", [])
                    if c["subject"] == sid and c["frame"] == i
                ]
                mask = follow.compose(prob, self.mask("base", i, sid), clicks)
                # Where two heroes touch, the surer tracker owns the pixel.
                for other in ids:
                    if other != sid:
                        theirs = self.mask("track", i, other)
                        mask[(theirs > 127) & (theirs > prob)] = 0
                sizes[sid].append(follow.area(mask))
                write(self.path("masks/composed", i, sid), mask)

        def composed(i):
            gray = cv2.cvtColor(self.image(i), cv2.COLOR_BGR2GRAY)
            return gray, {sid: self.mask("composed", i, sid) for sid in ids}

        current, following = None, composed(0)
        motion_field = follow.Motion(following[0].shape)
        for i in range(n):
            previous, current = current, following
            following = composed(i + 1) if i + 1 < n else None
            gray, layers = current
            motion_field.maps.clear()
            for j, sid in enumerate(ids):
                self.report("check", len(ids) * (n + i) + j, total)
                areas = sizes[sid]
                mask = layers[sid]
                prob = self.mask("track", i, sid)
                neighbors = [
                    (p[0], p[1][sid]) for p in (previous, following) if p is not None
                ]
                mask, found = follow.repair(
                    motion_field,
                    gray,
                    mask,
                    prob,
                    self.mask("base", i, sid),
                    neighbors,
                )
                near = [a for a in areas[max(0, i - 6) : i + 7] if a]
                if not mask.any() or (near and areas[i] < 0.6 * np.median(near)):
                    found["collapse"] = False
                if np.any(mask[[0, -1], :] > 127) or np.any(mask[:, [0, -1]] > 127):
                    found["cut_by_frame"] = False
                output = self.path("masks/final", i, sid)
                output.with_suffix(".json").unlink(missing_ok=True)
                write(output, mask)
                core = mask > 127
                score = float(prob[core].mean()) / 255 if core.any() else 0.0
                checks[j * n + i] = {
                    "subject": sid,
                    "frame": i,
                    "score": round(score, 4),
                    "reasons": list(found),
                    "fixed": bool(found) and all(found.values()),
                    "flagged": not all(found.values()),
                }
        self.commit("check", sig, checks=checks)
        self.report("check", total, total)

    def movement(self, i):
        gap = max(2, round(self.cfg.fps * 0.32))
        far = max(gap + 1, round(self.cfg.fps * 0.56))
        path = self.path("movement", i)
        if not path.exists() or read(path).ndim != 3:
            image = self.image(i)
            size = image.shape[1::-1]
            scale = min(1, 768 / max(size))

            def small(a):
                return cv2.resize(
                    a, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                )

            def foreground(k):
                return small(self.other(k, None))

            refs = (
                (small(self.image(k)), foreground(k))
                for k in (i - far, i - gap, i + gap, i + far)
                if 0 <= k < self.n
            )
            delta = motion.evidence(small(image), foreground(i), refs)
            if delta is None:
                delta = np.zeros((1, 1, 3), np.uint8)
            write(path, cv2.resize(delta, size))
        return read(path)

    def check(self, ids, sig):
        checks = []
        total = len(ids) * self.n
        model = None
        for j, sid in enumerate(ids):
            for i in range(self.n):
                self.report("check", j * self.n + i, total)
                output = self.path("masks/final", i, sid)
                stamp = output.with_suffix(".json")
                cached = load(stamp, {})
                if cached.get("key") == sig and output.exists():
                    checks.append(cached["check"])
                    continue
                mask = self.mask("base", i, sid)
                adjacent = [
                    self.mask("base", k, sid) for k in (i - 1, i + 1) if 0 <= k < self.n
                ]
                box = self.cache["boxes"][f"{sid}/{i}"]
                reasons, score = quality.assess(mask, adjacent, box)
                old = reasons.copy()
                human = False
                if (
                    self.cfg.quality == "draft"
                    and len(self.data["subjects"]) > 1
                    and mask.any()
                ):
                    h, g = [
                        read(self.path("raw", i, name)) for name in (HUMAN, GENERAL)
                    ]
                    region = mask > 95
                    human = (region & (h > 120) & (g > 120)).sum() < 0.78 * region.sum()
                    if human:
                        old.append("disagreement")
                name_is_draft = self.cfg.quality == "draft"
                if not name_is_draft and len(self.data["subjects"]) > 1:
                    seed = self.mask("draft", i, sid)
                    if missing_core(mask, seed):
                        old.append("lost_detail")
                if old:
                    image = self.image(i)
                    seed = self.mask("draft", i, sid)
                    if not seed.any() and adjacent:
                        seed = max(adjacent, key=cv2.countNonZero)
                    model = model or self.model(FINAL)
                    other = self.other(i, sid)
                    candidate, cbox = masks.recut(
                        model,
                        image,
                        seed,
                        0.46 if self.cfg.quality == "draft" else 0.75,
                        other,
                    )
                    if masks.touches(candidate, cbox):
                        self.guard()
                        candidate, cbox = masks.recut(
                            model, image, seed, float("inf"), other
                        )
                    _new, quality_score = quality.assess(candidate, adjacent, cbox)
                    support = self.mask("draft", i, sid)
                    if len(adjacent) == 2:
                        support = cv2.max(support, cv2.min(*adjacent))
                    if (
                        candidate.any()
                        and not dropped_part(mask, candidate, support)
                    ) and (
                        quality_score > score
                        or (
                            "lost_detail" in old
                            and not missing_core(candidate, seed)
                            and quality_score >= score - 0.12
                        )
                        or ("cut_by_frame" in old and quality_score >= score - 0.04)
                        or (
                            human
                            and quality_score >= score - 0.11
                            and 0.53
                            < cv2.countNonZero(candidate)
                            / max(1, cv2.countNonZero(mask))
                            < 1.65
                        )
                    ):
                        mask, box = candidate, cbox
                        name_is_draft = False
                if (
                    name_is_draft
                    and len(self.data["subjects"]) > 1
                    and len(adjacent) == 2
                    and mask.any()
                    and 320 <= max(mask.shape) <= 1536
                ):
                    seed = self.mask("draft", i, sid)
                    region = seed > 95
                    if region.any():
                        delta = self.movement(i)
                        if np.any(delta):
                            mask = motion.restore(
                                self.image(i),
                                mask,
                                seed,
                                adjacent,
                                self.other(i, sid),
                                delta,
                            )
                mask = quality.soften(mask, adjacent)
                if name_is_draft:
                    mask = quality.refine(self.image(i), masks.clean(mask))
                reasons, score = quality.assess(mask, adjacent, box)
                if "lost_detail" in old and missing_core(mask, seed):
                    reasons.append("lost_detail")
                if "disagreement" in old and name_is_draft:
                    reasons.append("disagreement")
                write(output, mask)
                checks.append(
                    {
                        "subject": sid,
                        "frame": i,
                        "score": score,
                        "reasons": reasons or old,
                        "fixed": bool(old and not reasons),
                        "flagged": bool(reasons),
                    }
                )
                save(stamp, {"key": sig, "check": checks[-1]})
        del model
        self.commit("check", sig, checks=checks)
        self.report("check", total, total)

    def analyze(self, ids, sig):
        poses = []
        hist = {sid: np.zeros(256, np.float64) for sid in ids}
        for i in range(self.n):
            self.report("loop", i, self.n)
            image = self.image(i)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            combined = np.zeros_like(gray)
            for sid in ids:
                m = self.mask("final", i, sid)
                combined = cv2.max(combined, m)
                hist[sid] += cv2.calcHist(
                    [gray], [0], (m > 180).astype(np.uint8), [256], [0, 256]
                ).ravel()
            poses.append(loops.pose(image, combined))
        ranked = loops.rank(poses, self.cfg.fps, self.guard)
        self.cache.update(
            centers=[p.center for p in poses],
            levels={str(sid): paint.levels(hist[sid]) for sid in ids},
        )
        self.commit("loop", sig, loops=ranked)
        self.report("loop", self.n, self.n)

    @safe
    def finish(self, subjects):
        valid = {s["id"] for s in self.data["subjects"]}
        if (
            "subjects" not in self.cache
            or not isinstance(subjects, list)
            or not subjects
            or any(type(i) != int or i not in valid for i in subjects)
            or len(set(subjects)) != len(subjects)
        ):
            raise EngineError("subject", "Invalid subject selection.")
        base_sig = key(
            ["biref-v3", self.cache["subjects"], subjects, self.cfg.quality]
        )
        clicks = self.data.get("points", [])
        available = tracker.available(self.mode)
        # A quick draft stays quick unless the visitor asked for corrections.
        names = available if self.cfg.quality == "final" or clicks else []
        sig = (
            key([base_sig, names, clicks, "follow-v3"]) if names else base_sig
        )
        self.data["tracker_available"] = bool(available)
        if self.begin("final", sig):
            with self.timed("final"):
                total = (2 if names else 1) * self.n * len(subjects)
                self.finalize(subjects, base_sig, total)
                tracked = bool(names) and self.follow(subjects, base_sig, names)
                self.cache["tracked"] = tracked
                warnings = [w for w in self.data["warnings"] if w != "tracker_failed"]
                if names and not tracked:
                    warnings.append("tracker_failed")
                    # Not the signature of success: the next run tries again.
                    sig = key([sig, "failed"])
                self.commit(
                    "final", sig, checks=[], loops=[], exports=[], warnings=warnings
                )
                self.report("final", total, total)
        tracked = self.cache.get("tracked", False)
        if names and not tracked:
            sig = self.cache["final"]
        self.data["tracker"] = "sam2" if tracked else "none"
        self.cache["used_points"] = clicks if tracked else []
        self.data["points_applied"] = self.cache["used_points"] == clicks
        if not tracked and len(self.data["subjects"]) > 1 and self.cfg.quality == "draft":
            sig = key([sig, "motion-v2"])
        if tracked:
            sig = key([sig, "repair-v12"])
        if self.begin("check", sig):
            with self.timed("check"):
                (self.check_tracked if tracked else self.check)(subjects, sig)
        if self.begin("loop", sig):
            with self.timed("loop"):
                self.analyze(subjects, sig)
        return self.render(subjects, sig)

    @safe
    def set_points(self, points):
        """Replace all visitor clicks; the next finish() tracks with them."""
        if "subjects" not in self.cache:
            raise EngineError("points", "Find subjects first.")
        points = check_points(
            points, {s["id"] for s in self.data["subjects"]}, self.n
        )
        self.data["points"] = points
        self.data["points_applied"] = self.cache.get("used_points", []) == points
        save(self.root / "state.json", self.data)

    def render(self, ids, sig):
        cfg = self.cfg
        look = [
            sig,
            cfg.style,
            cfg.palette,
            cfg.saturation,
            cfg.contrast,
            cfg.dab,
            cfg.edge,
        ]
        # Only what differs from the classic picture: older jobs stay valid.
        effects = {
            k: getattr(cfg, k) for k in EFFECTS if getattr(cfg, k) != getattr(Settings, k)
        }
        style = key([*look, "effects-v1", effects] if effects else look)
        clip = Clip(
            self.n,
            self.image,
            lambda i, sid: self.mask("final", i, sid),
            cfg.dab,
            self.guard,
        )
        stamps = self.cache.setdefault("painted", {})
        total = self.n * len(ids)
        start, painted = time.monotonic(), False
        keys = {}
        for sid in ids:
            for i in range(self.n):
                edit = self.path("masks/edited", i, sid)
                keys[f"{sid}/{i}"] = key(
                    [style, digest(edit) if edit.exists() else None]
                )
        stale = [t for t, k in keys.items() if t in stamps and stamps[t] != k]
        if stale:
            for token in stale:
                del stamps[token]
            for later in ("paint", "export"):
                self.cache.pop(later, None)
            save(self.manifest, self.cache)
        todo = []
        for j, sid in enumerate(ids):
            for i in range(self.n):
                token = f"{sid}/{i}"
                path = self.path("painted", i, sid)
                if stamps.get(token) != keys[token] or not path.exists():
                    todo.append((j, i, sid, token, path))

        def job(i, sid):
            edit = self.path("masks/edited", i, sid)
            mask = read(edit) if edit.exists() else self.mask("final", i, sid)
            return draw(clip, i, sid, mask, cfg, self.cache["levels"][str(sid)])

        # Jobs analysed before the light control lack the usual tone of the hero.
        for sid in ids if cfg.light and todo else ():
            if len(self.cache["levels"][str(sid)]) < 3:
                hist = np.zeros(256)
                for i in range(self.n):
                    self.guard()
                    gray = cv2.cvtColor(self.image(i), cv2.COLOR_BGR2GRAY)
                    inner = np.uint8(self.mask("final", i, sid) > 180)
                    hist += cv2.calcHist([gray], [0], inner, [256], [0, 256]).ravel()
                self.cache["levels"][str(sid)] = paint.levels(hist)

        # The classic filter is quick and uses every core by itself.
        large = self.data["frames"]["width"] * self.data["frames"]["height"] > 2_500_000
        workers = 1 if not effects or large else max(1, min(4, (os.cpu_count() or 1) // 2))
        # Followed once from the first frame, before the threads need it.
        for sid in ids if todo else ():
            if cfg.brush == "strokes":
                clip.seeds(sid)
            if cfg.ornament:
                clip.drifts(sid)
            elif effects:
                clip.centers(sid)
        pool = ThreadPoolExecutor(workers)
        try:
            running = deque()
            waiting = iter(todo)
            for item in islice(waiting, workers):
                running.append((item, pool.submit(job, *item[1:3])))
            while running:
                (j, i, sid, token, path), future = running.popleft()
                self.report("paint", j * self.n + i, total)
                painted = True
                write(path, future.result())
                stamps[token] = keys[token]
                self.cache.pop("export", None)
                if i % 8 == 0:
                    save(self.manifest, self.cache)
                for item in islice(waiting, 1):
                    running.append((item, pool.submit(job, *item[1:3])))
        finally:
            pool.shutdown(cancel_futures=True)
        if painted:
            self.data.setdefault("timing", {})["paint"] = round(
                time.monotonic() - start, 2
            )
        paint_sig = key([style, stamps])
        if self.begin("paint", paint_sig):
            self.commit("paint", paint_sig, exports=[])
            self.report("paint", total, total)
        choice = cfg.loop_choice
        ranked = self.data["loops"]
        if cfg.mode == "loop" and choice >= max(1, len(ranked)):
            raise EngineError("loop", "Unknown loop candidate.")
        sequence = loops.sequence(
            self.n, cfg.mode, ranked, choice, self.cache["centers"], cfg.hold
        )
        warnings = [w for w in self.data["warnings"] if w not in ("no_good_loop", "no_audio")]
        if cfg.mode == "loop" and not ranked:
            warnings.append("no_good_loop")
        base = key(
            [paint_sig, cfg.mode, choice, cfg.mobile_scale, cfg.webp_quality]
            + ([cfg.hold] if cfg.hold > 1 else [])
            + (["herd", cfg.herd, cfg.herd_spread] if cfg.herd > 1 else [])
        )
        bg = signature(self.root, cfg)
        export_sig = key([base, bg, cfg.shadow]) if bg else base
        source = Path(self.cache.get("video", self.root / "source"))
        if bg and (cfg.aspect or cfg.repeat != 1 or cfg.sound != "none"):
            audio = None
            if cfg.sound != "none":
                track = self.root / "sound.m4a" if cfg.sound == "file" else source
                if not track.is_file():
                    raise EngineError("sound", "Missing audio input.")
                audio = digest(track)
            if cfg.sound == "source":
                audio = [audio, cfg.start, cfg.end, self.data["shot"]["start"], sequence[0][0]]
            export_sig = key([export_sig, cfg.aspect, cfg.repeat, cfg.sound, audio])
        previous = self.cache.get("export")
        reuse = None
        if previous and self.cache.get("transparent", previous) == base:
            reuse = [item for item in self.data["exports"] if item["kind"] != "mp4"]
        if cfg.background == "photo" and not (self.root / "backdrop.png").is_file():
            self.cache.pop("export", None)
        if any(
            not (self.root / item["path"]).is_file() for item in self.data["exports"]
        ):
            self.cache.pop("export", None)
            reuse = None
        if self.begin("export", export_sig):
            frames = self.data["frames"]
            with self.timed("export"):
                items = export(
                    self.root,
                    replace(cfg, mode="range") if cfg.mode == "loop" and not ranked else cfg,
                    ids,
                    sequence,
                    (frames["width"], frames["height"]),
                    lambda i, n: self.report("export", i, n),
                    self.cancelled,
                    bg,
                    reuse,
                    source,
                    warnings,
                )
            self.cache["transparent"] = base
            self.commit(
                "export",
                export_sig,
                exports=items,
                loop_choice=choice,
                warnings=warnings,
            )
        return self.state()

    @safe
    def repaint(self):
        return self.finish(self.cache.get("selected", []))

    @safe
    def edit_mask(self, subject, frame, png):
        if (
            type(subject) != int
            or type(frame) != int
            or subject not in {s["id"] for s in self.data["subjects"]}
            or not 0 <= frame < self.n
        ):
            raise EngineError("mask", "Unknown subject or frame.")
        frames = self.data["frames"]
        with Image.open(png, formats=["PNG"]) as im:
            if (
                im.mode != "L"
                or im.size != (frames["width"], frames["height"])
                or im.is_animated
            ):
                raise EngineError("mask", "Expected a frame-sized grayscale PNG.")
            write(self.path("masks/edited", frame, subject), np.asarray(im))
