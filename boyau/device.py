"""A private socket isolates the engine from native CUDA failures."""

import ctypes
import os
import signal
import socket
import subprocess
import sys
import time

import numpy as np

from .media import EngineError


def die_with_parent(parent):
    """A model process must not outlive the job that started it and keep the card."""
    pr_set_pdeathsig = 1
    ctypes.CDLL(None, use_errno=True).prctl(pr_set_pdeathsig, signal.SIGKILL)
    if os.getppid() != parent:
        raise SystemExit(1)


def requested():
    device = os.environ.get("BOYAU_DEVICE", "auto")
    if device not in ("auto", "cuda", "cpu"):
        raise EngineError("device", "Expected BOYAU_DEVICE=auto, cuda or cpu.")
    return device


def limit():
    try:
        gib = float(os.environ.get("BOYAU_VRAM_GB", "6"))
        if not 0.01 <= gib <= 1024:
            raise ValueError
        return int(gib * 2**30)
    except ValueError as exc:
        raise EngineError("device", "Invalid BOYAU_VRAM_GB.") from exc


def session(path, cuda=False):
    import onnxruntime as ort

    ort.disable_telemetry_events()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = min(8, os.cpu_count() or 1)
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.log_severity_level = 3
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    providers = ["CPUExecutionProvider"]
    if cuda:
        ort.preload_dlls(directory="")
        providers.insert(
            0,
            (
                "CUDAExecutionProvider",
                {
                    "gpu_mem_limit": limit(),
                    "arena_extend_strategy": "kSameAsRequested",
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "cudnn_conv_use_max_workspace": "0",
                    "use_tf32": "0",
                },
            ),
        )
    s = ort.InferenceSession(str(path), opts, providers=providers)
    s.disable_fallback()
    if cuda and s.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA provider inactive")
    return s


def infer(s, tensor):
    return s.run([s.get_outputs()[0].name], {s.get_inputs()[0].name: tensor})[
        0
    ].squeeze()


def receive(sock, shape):
    result = np.empty(shape, np.float32)
    buf = memoryview(result).cast("B")
    while buf:
        n = sock.recv_into(buf)
        if not n:
            raise EOFError
        buf = buf[n:]
    return result


class GPU:
    def __init__(self, path, size):
        start = time.monotonic()
        self.sock, peer = socket.socketpair()
        self.sock.settimeout(180)
        self.size = size
        with peer:
            self.proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "boyau.device",
                    str(peer.fileno()),
                    str(path),
                    str(size),
                    str(os.getpid()),
                ],
                pass_fds=(peer.fileno(),),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

        try:
            with self.sock.makefile("rb") as header:
                self.start, self.load = map(float, header.readline().split())
            self.start -= start
        except (OSError, ValueError) as exc:
            self.close()
            raise RuntimeError("CUDA session failed") from exc

    def run(self, tensor):
        self.sock.sendall(np.ascontiguousarray(tensor))
        return receive(self.sock, (self.size, self.size))

    def close(self):
        self.sock.close()
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()


if __name__ == "__main__":
    fd, path, size, parent = sys.argv[1:]
    die_with_parent(int(parent))
    size = int(size)
    with socket.socket(fileno=int(fd)) as sock:
        start = time.monotonic()
        s = session(path, True)
        sock.sendall(f"{start} {time.monotonic() - start}\n".encode())
        while True:
            try:
                t = receive(sock, (1, 3, size, size))
            except EOFError:
                break
            result = infer(s, t)
            if result.shape != (size, size) or not np.isfinite(result).all():
                raise ValueError
            sock.sendall(np.ascontiguousarray(result, dtype=np.float32))
