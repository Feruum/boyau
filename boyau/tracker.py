"""SAM 2.1 video tracker with memory, run in its own process.

The process holds torch and the CUDA context only while it tracks, so the ONNX
models and the tracker never occupy the card together.
"""

import contextlib
import importlib.util
import json
import os
import resource
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from pathlib import Path

import numpy as np

from .device import die_with_parent, limit

# name: (hydra config, smallest CUDA memory in GiB that is worth a try)
MODELS = {
    "sam2.1-hiera-large": ("configs/sam2.1/sam2.1_hiera_l.yaml", 5.0),
    "sam2.1-hiera-base-plus": ("configs/sam2.1/sam2.1_hiera_b+.yaml", 3.5),
}


def weights(name):
    root = Path(os.environ.get("BOYAU_MODELS", "~/.rembg/models")).expanduser()
    return root / name / (name + ".pt")


def available(mode):
    """Model names that can run here, best first. Empty means: use the old method."""
    choice = os.environ.get("BOYAU_TRACKER", "auto")
    if mode == "cpu" or choice == "none":
        return []
    if not all(importlib.util.find_spec(m) for m in ("torch", "sam2", "hydra")):
        return []
    names = [n for n in MODELS if choice in ("auto", n) and weights(n).is_file()]
    return names if names and gpu_present() else []


def gpu_present():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.split()
        return bool(out) and int(out[0]) >= 3500
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


_active = ContextVar("tracker", default=None)


@contextlib.contextmanager
def session(timing, counts):
    worker = Worker(timing, counts)
    token = _active.set(worker)
    try:
        yield worker
    finally:
        _active.reset(token)
        worker.close()


def track(job, cancelled, progress):
    worker = _active.get()
    if worker:
        return worker.run(job, cancelled, progress)
    with session({}, {}) as worker:
        return worker.run(job, cancelled, progress)


class Worker:
    """One child per model, fresh inference state for each request."""

    def __init__(self, timing, counts):
        self.timing, self.counts = timing, counts
        self.proc = None

    def close(self):
        if self.proc is None:
            return
        proc, self.proc = self.proc, None
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        proc.stdout.close()
        with contextlib.suppress(BrokenPipeError):
            proc.stdin.close()
        if os.environ.get("BOYAU_TRACKER_DEBUG"):
            self.log.seek(0)
            sys.stderr.write(self.log.read()[-6000:])
        self.log.close()

    def run(self, job, cancelled, progress):
        name = job.get("model")
        if self.proc and (self.name != name or self.proc.poll() is not None):
            self.close()
        if not self.proc:
            self.name = name
            self.log = tempfile.TemporaryFile(mode="w+")  # noqa: SIM115
            self.started = time.monotonic()
            self.proc = subprocess.Popen(
                [sys.executable, "-m", "boyau.tracker", str(os.getpid())],
                stdout=subprocess.PIPE,
                stderr=self.log,
                stdin=subprocess.PIPE,
                text=True,
                env={
                    **os.environ,
                    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                },
            )
        proc = self.proc
        limit = float(os.environ.get("BOYAU_TRACKER_TIMEOUT", "180"))
        heard = time.monotonic()
        stop = threading.Event()

        def watch():
            while not stop.wait(0.25):
                if cancelled() or time.monotonic() - heard > limit:
                    proc.kill()
                    return

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            proc.stdin.write(json.dumps(job) + "\n")
            proc.stdin.flush()
            for line in proc.stdout:
                if line.startswith("done "):
                    stats = json.loads(line[5:])
                    if "start" in stats:
                        stats["start"] -= self.started
                    for k, v in stats.pop("counts").items():
                        self.counts[k] = self.counts.get(k, 0) + v
                    for k, v in stats.items():
                        key = "final_track_" + k
                        self.timing[key] = round(self.timing.get(key, 0) + v, 4)
                    return True
                try:
                    done, total = map(int, line.split())
                except ValueError:
                    continue
                heard = time.monotonic()
                progress(done, total)
        except BrokenPipeError:
            pass
        finally:
            stop.set()
            watcher.join()
        self.close()
        return False


class Frames:
    """A single decoded crop ahead, in the current propagation direction."""

    def __init__(self, paths, boxes, size, pool):
        self.paths, self.boxes, self.size = paths, boxes, size
        self.pool = pool
        self.pending = self.last = None
        self.io = 0

    def __len__(self):
        return len(self.paths)

    def decode(self, i):
        import cv2
        import torch

        start = time.monotonic()
        image = cv2.imread(self.paths[i])
        x0, y0, x1, y1 = self.boxes[i]
        roi = cv2.resize(
            image[y0:y1, x0:x1], (self.size, self.size), interpolation=cv2.INTER_CUBIC
        )
        rgb = roi[:, :, ::-1].astype(np.float32) / 255
        rgb -= np.float32((0.485, 0.456, 0.406))
        rgb /= np.float32((0.229, 0.224, 0.225))
        result = torch.from_numpy(rgb.transpose(2, 0, 1).copy())
        self.io += time.monotonic() - start
        return result

    def __getitem__(self, i):
        if self.pending == i:
            image = self.future.result()
        else:
            if self.pending is not None:
                self.future.cancel()
            image = self.pool.submit(self.decode, i).result()
        j = i - 1 if self.last is not None and i < self.last else i + 1
        self.last = i
        self.pending = j if 0 <= j < len(self) else None
        if self.pending is not None:
            self.future = self.pool.submit(self.decode, j)
        return image


class Features:
    """Extend SAM's one-frame cache. Never cache prompts, masks or temporal memory."""

    def __init__(self, predictor, budget):
        self.get = predictor._get_image_feature
        self.remaining = budget
        self.cache = {}
        self.positions = None
        self.hits = self.misses = 0

    def __call__(self, inference_state, frame_idx, batch_size):
        state = inference_state
        frames = state["images"]
        key = frames.paths[frame_idx], tuple(frames.boxes[frame_idx]), frames.size
        if key in self.cache:
            self.hits += 1
            state["cached_features"] = {frame_idx: self.cache[key]}
        elif frame_idx not in state["cached_features"]:
            self.misses += 1
        result = self.get(state, frame_idx, batch_size)
        if key not in self.cache and self.remaining:
            image, output = state["cached_features"][frame_idx]
            # SAM's sine positions depend only on the fixed encoder grid.
            tensors = [image, *output["backbone_fpn"]]
            if self.positions is None:
                tensors.extend(output["vision_pos_enc"])
            size = sum(t.untyped_storage().nbytes() for t in tensors)
            if size <= self.remaining:
                if self.positions is None:
                    self.positions = output["vision_pos_enc"]
                self.cache[key] = image, dict(output, vision_pos_enc=self.positions)
                self.remaining -= size
            else:
                self.remaining = 0
        return result


def build(name):
    import torch
    from sam2.build_sam import build_sam2_video_predictor

    torch.set_num_threads(4)
    return build_sam2_video_predictor(
        MODELS[name][0],
        str(weights(name)),
        device="cuda",
        apply_postprocessing=False,
        hydra_overrides_extra=[
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability=true",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_delta=0.05",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh=0.98",
            # A corrected frame must survive the second pass, not be tracked over.
            "++model.add_all_frames_to_correct_as_cond=true",
        ],
    )


def work(job, predictor, pool, stats):
    import cv2
    import torch
    from sam2 import sam2_video_predictor

    boxes = job["boxes"]
    frames = job["frames"]
    width, height = job["size"]
    cw, ch = boxes[0][2] - boxes[0][0], boxes[0][3] - boxes[0][1]
    images = Frames(frames, boxes, predictor.image_size, pool)
    sam2_video_predictor.load_video_frames = lambda **kw: (images, ch, cw)
    out = Path(job["out"])
    n = len(frames)

    def local(i, x, y):
        x0, y0, _, _ = boxes[i]
        return [x - x0, y - y0]

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = predictor.init_state(
            str(out), offload_video_to_cpu=True, offload_state_to_cpu=True
        )
        for prompt in job["prompts"]:
            i = prompt["frame"]
            x0, y0, x1, y1 = boxes[i]
            if prompt.get("mask"):
                mask = cv2.imread(prompt["mask"], cv2.IMREAD_GRAYSCALE)[y0:y1, x0:x1]
                predictor.add_new_mask(state, i, 1, mask > 127)
            else:
                pts = prompt.get("points") or []
                box = prompt.get("box")
                if box:
                    box = np.float32(local(i, *box[:2]) + local(i, *box[2:]))
                predictor.add_new_points_or_box(
                    state,
                    i,
                    1,
                    points=np.float32([local(i, x, y) for x, y, _ in pts])
                    if pts
                    else None,
                    labels=np.int32([p[2] for p in pts]) if pts else None,
                    box=box,
                )
        first = min(p["frame"] for p in job["prompts"])

        clicks = job.get("clicks") or []

        def propagate(label, save=True):
            start = time.monotonic()
            done = set()
            for reverse in (False, True):
                if reverse and first == 0:
                    break
                for i, _ids, logits in predictor.propagate_in_video(
                    state, start_frame_idx=first, reverse=reverse
                ):
                    if i in done:
                        continue
                    done.add(i)
                    if not save:
                        print(len(done), n, flush=True)
                        continue
                    prob = torch.sigmoid(logits[0, 0].float()).mul(255).round()
                    full = np.zeros((height, width), np.uint8)
                    x0, y0, x1, y1 = boxes[i]
                    full[y0:y1, x0:x1] = prob.byte().cpu().numpy()
                    before = time.monotonic()
                    if not cv2.imwrite(str(out / f"{i:05d}.png"), full):
                        raise OSError("tracker mask")
                    stats["write"] += time.monotonic() - before
                    print(len(done), n, flush=True)

            if len(done) != n:
                raise RuntimeError("Incomplete track")
            stats[label] = time.monotonic() - start

        propagate("propagate", not clicks)
        # Visitor clicks refine the tracked mask of their frame, then spread again.
        prompted = {p["frame"] for p in job["prompts"]}
        for click in clicks:
            i = click["frame"]
            pts = click["points"]
            predictor.add_new_points_or_box(
                state,
                i,
                1,
                points=np.float32([local(i, x, y) for x, y, _ in pts]),
                labels=np.int32([p[2] for p in pts]),
                clear_old_points=i not in prompted,
            )
        if clicks:
            first = min(first, *(c["frame"] for c in clicks))
            propagate("clicks")
    stats["decode"] = images.io
    peak = torch.cuda.max_memory_reserved() // 2**20
    ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    (out / "peak.json").write_text(
        json.dumps({"vram_mib": int(peak), "ram_mib": int(ram)})
    )


def serve():
    predictor = None
    for line in sys.stdin:
        job = json.loads(line)
        stats = {"write": 0, "counts": {"passes": 1}}
        if predictor is None:
            start = stats["start"] = time.monotonic()
            predictor = build(job["model"])
            import torch

            free, _ = torch.cuda.mem_get_info()
            headroom = min(free, limit() - torch.cuda.memory_reserved())
            budget = max(0, min(1280 << 20, headroom - (2 << 30)))
            features = Features(predictor, budget)
            predictor._get_image_feature = features
            stats["load"] = time.monotonic() - start
            stats["counts"]["loads"] = 1
        before = time.monotonic()
        features.hits = features.misses = 0
        with ThreadPoolExecutor(1) as pool:
            try:
                work(job, predictor, pool, stats)
            except torch.cuda.OutOfMemoryError:
                if not features.cache:
                    raise
                # Release the failed state (including its traceback) before retry.
                features.cache.clear()
                features.positions = None
                features.remaining = 0
                stats["counts"]["oom_retries"] = 1
            if "oom_retries" in stats["counts"]:
                torch.cuda.empty_cache()
                work(job, predictor, pool, stats)
        stats["passes"] = time.monotonic() - before
        stats["counts"].update(hits=features.hits, misses=features.misses)
        print("done", json.dumps(stats), flush=True)


if __name__ == "__main__":
    die_with_parent(int(sys.argv[1]))
    serve()
