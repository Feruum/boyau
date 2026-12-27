import json
import zipfile
from typing import ClassVar

import cv2
import numpy as np
import pytest
from PIL import Image

from boyau import engine, loops, quality
from boyau.engine import Cancelled, Engine, EngineError, Settings


class ThresholdModel:
    calls: ClassVar[list[str]] = []

    def __init__(self, name):
        self.name = name

    def __call__(self, image):
        self.calls.append(self.name)
        return (image.max(axis=2) > 110).astype(np.uint8) * 255


@pytest.fixture
def video(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "Model", ThresholdModel)
    ThresholdModel.calls.clear()
    path = tmp_path / "a space ; clip.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 96))
    assert out.isOpened()
    for i in range(18):
        frame = np.zeros((96, 160, 3), np.uint8)
        cv2.rectangle(frame, (12 + i, 25), (36 + i, 69), (20, 150, 240), -1)
        cv2.circle(frame, (116 - i, 48), 16, (240, 130, 20), -1)
        out.write(frame)
    out.release()
    return path


@pytest.mark.parametrize(
    "change",
    [
        {"extra": 2},
        {"fps": float("nan")},
        {"max_side": True},
        {"end": 0},
        {"start": 2, "end": 1},
        {"quality": "high"},
        {"style": "unknown"},
        {"mode": "bounce"},
        {"palette": ["#fff"] * 3},
        {"palette": "#ABC"},
        {"mobile_scale": 1.1},
        {"webp_quality": -3},
        {"dab": 3.5},
        {"edge": float("inf")},
        {"loop_choice": False},
        {"brush": "spray"},
        {"texture": 1},
        {"hold": 4},
        {"outline": 1.5},
    ],
)
def test_validation(change):
    with pytest.raises(ValueError):
        Settings.from_dict(change)
    assert Settings.from_dict(Settings().to_dict()) == Settings()


def test_full_job_and_resume(tmp_path, video):
    job = tmp_path / "job"
    events = []
    cfg = Settings(
        start=0.1, end=1.3, fps=10, max_side=128, quality="final", mode="pingpong"
    )
    e = Engine(job, cfg, progress=lambda *a: events.append(a))
    assert e.probe(video)["codec"] == "mjpeg"
    s = e.draft(video)
    assert s["frames"] == {"width": 128, "height": 76, "count": 12, "fps": 10}
    assert [t["coverage"] for t in s["subjects"]] == [1, 1]
    result = e.finish([1, 2])
    assert result == json.loads((job / "state.json").read_text())
    assert list(dict.fromkeys(ev[0] for ev in events)) == list(engine.STAGES)
    assert len(result["checks"]) == 24
    assert engine.FINAL in ThresholdModel.calls
    for item in result["exports"]:
        path = job / item["path"]
        assert path.stat().st_size == item["bytes"] > 0
        if item["kind"] == "atlas":
            assert Image.open(path).width <= 4096
        if item["kind"] == "json":
            doc = json.loads(path.read_text())
            assert len(doc["frames"]) == 22 and len(doc["sprites"]) == 44
        if item["kind"] == "zip":
            with zipfile.ZipFile(path) as z:
                assert len(z.namelist()) == 22
                with z.open("00000.png") as f:
                    assert Image.open(f).getextrema()[3] == (0, 255)
        if item["kind"] == "webm":
            assert e.probe(path)["has_alpha"]
        if item["kind"] == "preview":
            assert Image.open(path).n_frames > 1
    events.clear()
    calls = len(ThresholdModel.calls)
    assert e.draft(video) == result
    assert e.finish([1, 2]) == result and not events
    assert len(ThresholdModel.calls) == calls
    paths = list((job / "painted").glob("*/*.png"))
    before = {p: p.stat().st_mtime_ns for p in paths}
    png = tmp_path / "mask.png"
    Image.new("L", (128, 76), 0).save(png)
    e.edit_mask(1, 3, png)
    Engine(job, cfg).repaint()
    assert [p for p in paths if p.stat().st_mtime_ns != before[p]] == [
        job / "painted/1/00003.png"
    ]
    cfg.style = "gold"
    Engine(job, cfg, progress=lambda *a: events.append(a)).repaint()
    assert {a[0] for a in events} == {"paint", "export"}
    assert len(ThresholdModel.calls) == calls


def test_cancel_and_resume(tmp_path, video):
    job = tmp_path / "job"
    cfg = Settings(fps=10, end=0.6)
    e = Engine(job, cfg, cancelled=lambda: len(ThresholdModel.calls) >= 3)
    with pytest.raises(Cancelled):
        e.draft(video)
    assert e.state()["stage"] == "extract"
    e = Engine(job, cfg)
    e.draft(video)
    assert len(ThresholdModel.calls) == 12
    with pytest.raises(EngineError):
        e.finish([True])
    with pytest.raises(EngineError):
        e.edit_mask(1, 0, job / "frames/00000.jpg")
    s = e.finish([1])
    assert s["warnings"] == ["no_good_loop"]
    assert len(s["checks"]) == 6


def test_refuse_playlist(tmp_path):
    f = tmp_path / "x.mp4"
    f.write_text("#EXTM3U\n#EXTINF:1,\nhttps://example.invalid/a.ts")
    with pytest.raises(EngineError) as exc:
        Engine(tmp_path, Settings()).probe(f)
    assert str(f) not in exc.value.message


def test_loop_alignment():
    poses = []
    for i in range(27):
        m = np.zeros((112, 170), np.uint8)
        cv2.rectangle(m, (50 + i, 35), (95 + i, 70), 255, -1)
        cv2.line(
            m, (70 + i, 52), (70 + i + round(38 * np.sin(i * np.pi / 6)), 100), 255, 10
        )
        poses.append(loops.pose(cv2.merge([m] * 3), m))
    best = loops.rank(poses, 12, lambda: None)
    assert best[0]["score"] > 0.99 and (best[0]["end"] - best[0]["start"]) % 12 == 0
    seq = loops.sequence(len(poses), "loop", best, 0, [p.center for p in poses])
    assert len({i + x for i, x, _ in seq}) == 1
    assert not loops.rank([poses[0]] * 25, 12, lambda: None)


def test_checks_and_motion():
    m = np.zeros((100, 140), np.uint8)
    cv2.rectangle(m, (30, 20), (80, 80), 255, -1)
    m[30:60, 40:65] = 0
    m[2:15, 115:125] = 255
    small = np.zeros_like(m)
    small[30:40, 30:40] = 255
    reasons, _ = quality.assess(m, [small], (30, 20, 81, 81))
    assert set(reasons) == {"holes", "scraps", "area_jump", "contour_jump", "crop_edge"}
    assert quality.assess(m * 0, [])[0] == ["empty"]
    assert np.array_equal(quality.soften(m, [small, small]), m)


def test_cli(tmp_path, video, capsys):
    from boyau.cli import main

    args = [
        "run",
        str(video),
        "--start",
        "0.2",
        "--end",
        "0.6",
        "--out",
        str(tmp_path / "job"),
        "--mode",
        "range",
    ]
    assert main([*args, "--draft-only"]) == 0
    assert json.loads(capsys.readouterr().out)["stage"] == "subjects"
    assert main([*args, "--subject", "1", "--subject", "2", "--style", "night"]) == 0
    assert json.loads(capsys.readouterr().out)["stage"] == "export"


def test_crossing_and_split():
    from boyau.masks import associate

    tracks = []
    for i in range(12):
        a = np.zeros((80, 160, 3), np.uint8)
        cv2.circle(a, (25 + 10 * i, 35), 14, (230, 20, 30), -1)
        cv2.circle(a, (135 - 10 * i, 50), 14, (20, 30, 230), -1)
        parts = associate(tracks, i, a, np.uint8(a.max(2) > 60) * 255)
        assert set(parts) == {1, 2}
        assert not np.any(parts[1] & parts[2])
    assert tracks[0].center[0] > tracks[1].center[0]


def test_crop_and_fill():
    from boyau import masks, paint

    a = np.full((120, 180, 3), (0, 255, 0), np.uint8)
    m = np.zeros(a.shape[:2], np.uint8)
    m[42:74, 77:98] = 255
    a[m > 0] = (35, 40, 190)
    inner = masks.crop(m, 0.1)
    outer = masks.crop(m, 0.9)
    assert outer[0] < inner[0] < inner[2] < outer[2]
    for style in ("steppe", "gold", "ink", "night", "poster"):
        output = paint.paint(a, m, Settings(style=style), [0, 255])
        assert output.shape == (120, 180, 4)
        assert output[50, 85, 3] == 255 and output[20, 20, 3] == 0
        assert (output[output[:, :, 3] > 0, 1] < 200).all()


def test_atlas_pages(tmp_path):
    from boyau.export import Atlas

    atlas = Atlas(tmp_path, "large", 1, 80)
    for i in range(3):
        atlas.add(i, 1, np.full((32, 2100, 4), 255, np.uint8), (0, 0))
    atlas.flush()
    assert atlas.pages[0]["width"] == 2100
    assert atlas.pages[0]["height"] == 100


def test_download(tmp_path, monkeypatch):
    import hashlib
    import io
    import runpy
    from pathlib import Path

    installer = runpy.run_path(
        str(Path(__file__).resolve().parents[2] / "scripts/download_models.py")
    )
    monkeypatch.setenv("BOYAU_MODELS", str(tmp_path))
    install = installer["install"]
    payload = b"test weights"
    monkeypatch.setitem(
        installer["FILES"], "test", ("weights", hashlib.sha256(payload).hexdigest())
    )
    monkeypatch.setitem(
        install.__globals__, "urlopen", lambda *a, **kw: io.BytesIO(payload)
    )
    install("test")
    path = tmp_path / "test/test.onnx"
    assert path.read_bytes() == payload
    path.write_bytes(b"other content")
    with pytest.raises(ValueError):
        install("test")


def test_resume_check_and_export(tmp_path, video):
    job = tmp_path / "job"
    cfg = Settings(fps=10, end=0.8, mode="range")
    seen = []
    e = Engine(
        job,
        cfg,
        progress=lambda stage, i, n: seen.append((stage, i)),
        cancelled=lambda: ("check", 2) in seen,
    )
    e.draft(video)
    with pytest.raises(Cancelled):
        e.finish([1])
    path = job / "masks/final/1/00000.png"
    stamp = path.stat().st_mtime_ns
    e = Engine(job, cfg)
    e.finish([1])
    assert path.stat().st_mtime_ns == stamp
    demo = job / "export/demo.html"
    import base64

    assert (
        base64.b64decode(demo.read_text().split("base64,")[1].split('"')[0])
        == (job / "export/animation.webm").read_bytes()
    )
    demo.unlink()
    e.repaint()
    assert demo.exists()


def test_motion_rejects_stationary_and_recovers_dark_leg():
    from boyau.motion import evidence, recover_leg

    image = np.zeros((128, 180, 3), np.uint8)
    blank = image[:, :, 0].copy()
    assert evidence(image, blank, []) is None
    m = blank.copy()
    m[20:80, 60:98] = 255
    n = m.copy()
    n[68:112, 80:90] = 255
    assert np.array_equal(m, recover_leg(m, [n, n], blank, blank))
    assert recover_leg(m, [n, n], blank, n)[95, 84] == 255


def test_input_change_invalidates_frames(tmp_path, video):
    job = tmp_path / "job"
    cfg = Settings(end=0.6, fps=10)
    e = Engine(job, cfg)
    e.draft(video)
    e.edit_mask(1, 2, job / "masks/draft/1/00002.png")
    cfg.end = 0.4
    new = Engine(job, cfg).draft(video)
    assert new["frames"]["count"] == 4
    assert not (job / "masks/edited/1/00002.png").exists()
    assert list(job.glob("previous-edits-*/1/00002.png"))
    assert len(ThresholdModel.calls) == 20


def test_every_final_frame_and_suspicious_draft(tmp_path, video):
    from boyau.storage import write

    for quality_name in ("final", "draft"):
        e = Engine(
            tmp_path / quality_name,
            Settings(quality=quality_name, mode="range", fps=10, end=0.6),
        )
        e.draft(video)
        # Drop one detection. Both quality levels should recover it via BiRefNet.
        mask = e.mask("draft", 2, 1)
        write(e.path("masks/draft", 2, 1), np.zeros_like(mask))
        ThresholdModel.calls.clear()
        result = e.finish([1])
        assert ThresholdModel.calls.count(engine.FINAL) >= (
            e.n if quality_name == "final" else 1
        )
        assert set(ThresholdModel.calls) == {engine.FINAL}
        assert e.mask("final", 2, 1).any()
        assert len(result["checks"]) == e.n


def test_no_tracking_across_cut(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "Model", ThresholdModel)
    path = tmp_path / "cut.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 96))
    for i in range(12):
        image = np.full((96, 160, 3), 85 if i < 4 else 0, np.uint8)
        cv2.circle(image, (30 if i < 4 else 125, 50), 15, (255, 200, 50), -1)
        out.write(image)
    out.release()
    e = Engine(tmp_path / "job", Settings(fps=10))
    state = e.draft(path)
    assert state["shot"] == {"start": 4, "end": 12, "cuts": [4]}
    assert state["frames"]["count"] == 8
    assert state["subjects"][0]["bbox"][0] > 100
    result = e.finish([1])
    assert "shot_change" in result["warnings"]
    assert all(c["end"] < 8 for c in result["loops"])
