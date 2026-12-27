import os
import time
from pathlib import Path

import cv2
import numpy as np

from . import device
from .media import EngineError

GENERAL = "isnet-general-use"
HUMAN = "u2net_human_seg"
FINAL = "birefnet-general-lite"


def model_path(name):
    root = Path(os.environ.get("BOYAU_MODELS", "~/.rembg/models")).expanduser()
    return root / name / (name + ".onnx")


class Model:
    def __init__(self, name, mode=None):
        self.name = name
        self.mode = mode or device.requested()
        self.device = None
        self.gpu = self.session = None
        self.size = 320 if name == HUMAN else 1024
        self.start = self.load = self.infer = 0.0
        self.report = None
        self.fallback = False
        if self.mode != "cpu":
            device.limit()

    def close(self):
        if self.gpu is not None:
            self.gpu.close()
            self.gpu = None
        self.session = None

    def __del__(self):
        if hasattr(self, "gpu"):
            self.close()

    def _predict(self, tensor):
        if self.mode != "cpu" and not self.fallback:
            try:
                if self.gpu is None:
                    self.gpu = device.GPU(model_path(self.name), self.size)
                    self.start += getattr(self.gpu, "start", 0)
                    self.load += getattr(self.gpu, "load", 0)
                start = time.monotonic()
                result = self.gpu.run(tensor)
                self.infer += time.monotonic() - start
                return result, "cuda"
            except (OSError, EOFError, RuntimeError, MemoryError) as exc:
                self.close()
                if self.mode == "cuda":
                    raise EngineError(
                        "cuda",
                        "CUDA inference failed. Check driver, runtime and memory.",
                    ) from exc
                self.fallback = True
        if self.session is None:
            start = time.monotonic()
            self.session = device.session(model_path(self.name))
            self.load += time.monotonic() - start
        start = time.monotonic()
        result = device.infer(self.session, tensor)
        self.infer += time.monotonic() - start
        return result, "cpu"

    def __call__(self, image):
        size = self.size
        rgb = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)[
            :, :, ::-1
        ].astype(np.float32)
        rgb /= max(float(rgb.max()), 1)
        if self.name == GENERAL:
            rgb -= 0.5
        else:
            rgb -= (0.485, 0.456, 0.406)
            rgb /= (0.229, 0.224, 0.225)
        result, actual = self._predict(rgb.transpose(2, 0, 1)[None])
        if actual != self.device:
            self.device = actual
            if self.report:
                self.report(actual, self.fallback)
        if self.name == FINAL:
            result = 1 / (1 + np.exp(-result.clip(-40, 40)))
        mask = cv2.normalize(result, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        return cv2.resize(mask, image.shape[1::-1], interpolation=cv2.INTER_CUBIC)
