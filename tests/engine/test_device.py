import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from boyau import device, models
from boyau.engine import Engine, EngineError, Settings


@pytest.mark.parametrize("fail_after", [0, 1])
def test_fallback(monkeypatch, tmp_path, fail_after):
    closed = []

    class GPU:
        def __init__(self, *args):
            self.calls = 0

        def run(self, t):
            self.calls += 1
            if self.calls > fail_after:
                raise RuntimeError("CUDA OOM")
            return t[0, 0]

        def close(self):
            closed.append(True)

    monkeypatch.setenv("BOYAU_DEVICE", "auto")
    monkeypatch.setattr(device, "GPU", GPU)
    monkeypatch.setattr(device, "session", lambda path: object())
    monkeypatch.setattr(device, "infer", lambda s, t: t[0, 0])
    e = Engine(tmp_path, Settings())
    model = e.model(models.HUMAN)
    for _ in range(3):
        model(np.zeros((24, 32, 3), np.uint8))
    assert closed == [True]
    assert e.state()["device"] == ("mixed" if fail_after else "cpu")
    assert e.state()["warnings"] == ["cuda_fallback"]
    strict = models.Model(models.HUMAN, "cuda")
    with pytest.raises(EngineError):
        for _ in range(2):
            strict(np.zeros((32, 32, 3), np.uint8))


def test_invalid_device(monkeypatch):
    monkeypatch.setenv("BOYAU_DEVICE", "other")
    with pytest.raises(EngineError):
        device.requested()


def test_shots(tmp_path):
    from boyau.media import longest_shot

    for i in range(9):
        cv2.imwrite(
            str(tmp_path / f"{i:05d}.jpg"),
            np.full((32, 32, 3), 30 if i < 3 else 200, np.uint8),
        )
    assert longest_shot(tmp_path, 9, lambda: None) == (3, 9, [3])
    assert len(list(tmp_path.glob("*.jpg"))) == 6
    assert cv2.imread(str(tmp_path / "00000.jpg")).mean() == 200


@pytest.mark.parametrize("name", [models.HUMAN, models.GENERAL, models.FINAL])
def test_cuda_agreement(name):
    if not Path("/dev/nvidiactl").exists() or os.getenv("CUDA_VISIBLE_DEVICES") in (
        "",
        "-1",
    ):
        pytest.skip("No visible NVIDIA device")
    import onnxruntime as ort

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        pytest.skip("CPU wheel")
    if not models.model_path(name).exists():
        pytest.skip("Weights unavailable")
    from boyau.media import run

    video = Path("tests/media/fight.mp4")
    if not video.exists():
        pytest.skip("Local clip unavailable")
    raw = run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "2",
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            "mov",
            "-i",
            str(video),
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-threads",
            "1",
            "-",
        ]
    )
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    gpu = models.Model(name, "cuda")
    actual = gpu(image)
    assert gpu.device == "cuda"
    gpu.close()
    cpu = models.Model(name, "cpu")
    expected = cpu(image)
    cpu.close()
    assert cv2.absdiff(expected, actual).mean() < 2.55
    a, b = expected > 127, actual > 127
    assert (a & b).sum() / max(1, (a | b).sum()) > 0.96
