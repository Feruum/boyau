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
from pathlib import Path

import numpy as np

from .device import die_with_parent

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


def track(job, cancelled, progress):
    """Run one tracking job. Returns False when the worker failed (e.g. no memory)."""
    with tempfile.TemporaryDirectory(dir=job["out"]) as tmp:
        spec = Path(tmp) / "job.json"
        spec.write_text(json.dumps(job))
        with (Path(tmp) / "log.txt").open("w+") as log:
            proc = subprocess.Popen(
                [sys.executable, "-m", "boyau.tracker", str(spec), str(os.getpid())],
                stdout=subprocess.PIPE,
                stderr=log,
                stdin=subprocess.DEVNULL,
                text=True,
                env={**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
            )
            stop = threading.Event()

            # A stalled worker says nothing: kill it, so the fallback can run.
            limit = float(os.environ.get("BOYAU_TRACKER_TIMEOUT", "180"))
            heard = [time.monotonic()]

            def watch():
                while not stop.wait(0.25):
                    if cancelled() or time.monotonic() - heard[0] > limit:
                        proc.kill()
                        return

            watcher = threading.Thread(target=watch, daemon=True)
            watcher.start()
            try:
                for line in proc.stdout:
                    heard[0] = time.monotonic()
                    with contextlib.suppress(ValueError):
                        done, total = map(int, line.split())
                        progress(done, total)
                proc.wait(timeout=60)
            finally:
                stop.set()
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            if proc.returncode and os.environ.get("BOYAU_TRACKER_DEBUG"):
                log.seek(0)
                sys.stderr.write(log.read()[-6000:])
            return proc.returncode == 0


class Frames:
    """Lazy replacement for the SAM 2 frame loader: crops are read when needed."""

    def __init__(self, paths, boxes, size):
        self.paths, self.boxes, self.size = paths, boxes, size
        self.cache = {}

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import cv2
        import torch

        if i not in self.cache:
            image = cv2.imread(self.paths[i])
            x0, y0, x1, y1 = self.boxes[i]
            roi = cv2.resize(
                image[y0:y1, x0:x1], (self.size, self.size), interpolation=cv2.INTER_CUBIC
            )
            rgb = roi[:, :, ::-1].astype(np.float32) / 255
            rgb -= np.float32((0.485, 0.456, 0.406))
            rgb /= np.float32((0.229, 0.224, 0.225))
            self.cache = {i: torch.from_numpy(rgb.transpose(2, 0, 1).copy())}
        return self.cache[i]


def work(spec):
    import cv2
    import torch
    from sam2 import sam2_video_predictor
    from sam2.build_sam import build_sam2_video_predictor

    job = json.loads(Path(spec).read_text())
    name = job["model"]
    boxes = job["boxes"]
    frames = job["frames"]
    width, height = job["size"]
    cw, ch = boxes[0][2] - boxes[0][0], boxes[0][3] - boxes[0][1]

    def loader(video_path, image_size, **_):
        return Frames(frames, boxes, image_size), ch, cw

    sam2_video_predictor.load_video_frames = loader
    torch.set_num_threads(4)
    predictor = build_sam2_video_predictor(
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
                    points=np.float32([local(i, x, y) for x, y, _ in pts]) if pts else None,
                    labels=np.int32([p[2] for p in pts]) if pts else None,
                    box=box,
                )
        first = min(p["frame"] for p in job["prompts"])

        def propagate():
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
                    prob = torch.sigmoid(logits[0, 0].float()).mul(255).round()
                    full = np.zeros((height, width), np.uint8)
                    x0, y0, x1, y1 = boxes[i]
                    full[y0:y1, x0:x1] = prob.byte().cpu().numpy()
                    cv2.imwrite(str(out / f"{i:05d}.png"), full)
                    print(len(done), n, flush=True)

        propagate()
        # Visitor clicks refine the tracked mask of their frame, then spread again.
        clicks = job.get("clicks") or []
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
            propagate()
    peak = torch.cuda.max_memory_reserved() // 2**20
    ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    (out / "peak.json").write_text(
        json.dumps({"vram_mib": int(peak), "ram_mib": int(ram)})
    )


if __name__ == "__main__":
    die_with_parent(int(sys.argv[2]))
    work(sys.argv[1])
