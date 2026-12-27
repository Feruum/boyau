"""Benchmark each model in a fresh process. Sample NVIDIA process memory by PID."""

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from boyau.media import EngineError
from boyau.models import FINAL, GENERAL, HUMAN, Model


def rss(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def sample(model, stop, peaks, ram):
    smi = shutil.which("nvidia-smi")
    while not stop.is_set():
        gpu = model.gpu
        if gpu:
            ram.append(rss(os.getpid()) + rss(gpu.proc.pid))
        if gpu and smi:
            try:
                output = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-compute-apps=pid,used_gpu_memory",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=3,
                    stderr=subprocess.DEVNULL,
                )
                for row in output.splitlines():
                    pid, mib = row.split(",")
                    if int(pid) == gpu.proc.pid:
                        peaks.append(int(mib))
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
        stop.wait(0.1)


def measure(name, args):
    import cv2
    import numpy as np

    image = np.zeros((432, 768, 3), np.uint8)
    cv2.circle(image, (400, 200), 140, (60, 140, 240), -1)
    if args.image:
        image = cv2.imread(str(args.image))
        if image is None:
            raise ValueError("Cannot open input image")
    model = Model(name, args.device)
    stop = threading.Event()
    peaks = []
    ram = [0]
    watcher = threading.Thread(target=sample, args=(model, stop, peaks, ram))
    watcher.start()
    row = {
        "model": name,
        "requested": args.device,
        "device": None,
        "first_s": None,
        "seconds_per_frame": None,
    }
    try:
        t = time.perf_counter()
        model(image)
        row["first_s"] = round(time.perf_counter() - t, 4)
        t = time.perf_counter()
        for _ in range(args.frames):
            model(image)
        row["seconds_per_frame"] = round((time.perf_counter() - t) / args.frames, 4)
        row["device"] = model.device
        row["fallback"] = model.fallback
    except EngineError as e:
        row["error"] = e.code
    finally:
        stop.set()
        if watcher.is_alive():
            watcher.join()
        model.close()
    row["peak_vram_mib"] = max(peaks, default=None)
    row["peak_ram_mib"] = round(
        max(
            max(ram),
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        )
        / 1024,
        1,
    )
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--device",
        choices=["cpu", "cuda", "auto"],
        default=os.getenv("BOYAU_DEVICE", "auto"),
    )
    p.add_argument("--frames", type=int, default=3)
    p.add_argument("--image", type=Path)
    p.add_argument("--json", type=Path)
    p.add_argument("--model", choices=[GENERAL, HUMAN, FINAL])
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.frames < 1:
        p.error("Use at least one timed frame")
    if args.worker:
        print(json.dumps(measure(args.model, args)))
        return 0
    rows = []
    print(f"{'Model':24} Device  First(s)   s/frame  VRAM(MiB)  RAM(MiB)", flush=True)
    for name in [args.model] if args.model else [HUMAN, GENERAL, FINAL]:
        cmd = [
            sys.executable,
            __file__,
            "--worker",
            "--model",
            name,
            "--device",
            args.device,
            "--frames",
            str(args.frames),
        ]
        if args.image:
            cmd += ["--image", str(args.image)]
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if proc.returncode:
            row = {"model": name, "error": "worker failed", "status": proc.returncode}
        else:
            row = json.loads(proc.stdout)
        rows.append(row)
        values = [
            str(row.get(k) if row.get(k) is not None else "-")
            for k in (
                "device",
                "first_s",
                "seconds_per_frame",
                "peak_vram_mib",
                "peak_ram_mib",
            )
        ]
        print(
            f"{name:24} {values[0]:6} " + " ".join(v.rjust(9) for v in values[1:]),
            flush=True,
        )
    data = json.dumps(rows, indent=2)
    print(data)
    if args.json:
        args.json.write_text(data + "\n")
    return int(any("error" in r for r in rows))


if __name__ == "__main__":
    sys.exit(main())
