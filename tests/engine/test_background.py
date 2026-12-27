import json
import subprocess

import cv2
import pytest
from PIL import Image
from test_engine import video  # noqa: F401

from boyau import cli
from boyau.engine import Engine, EngineError, Settings
from boyau.export import export
from boyau.storage import digest


@pytest.mark.parametrize(
    "patch",
    [
        {"background": 0},
        {"background": "#123"},
        {"background": "a.jpg"},
        {"background": []},
        {"background_paint": 1},
        {"shadow": True},
        {"shadow": -1},
        {"shadow": 1.1},
        {"shadow": float("nan")},
    ],
)
def test_invalid(patch):
    with pytest.raises(ValueError):
        Settings.from_dict(patch)


def test_background(tmp_path, video):  # noqa: F811
    job = tmp_path / "out"
    cfg = Settings(end=0.6, fps=10, mode="pingpong", hold=2)
    engine = Engine(job, cfg)
    engine.draft(video)
    state = engine.finish([1])
    files = {job / f["path"]: digest(job / f["path"]) for f in state["exports"]}
    events = []

    def repaint():
        return Engine(job, cfg, lambda stage, *a: events.append(stage)).repaint()

    cfg.background = "photo"
    with pytest.raises(EngineError, match="photo"):
        repaint()
    photo = job / "background.jpg"
    Image.new("RGB", (30, 60), "green").save(photo)
    result = repaint()
    assert result["exports"][0]["kind"] == "mp4"
    cache = job / "backdrop.png"
    stamp = cache.stat().st_mtime_ns
    cfg.shadow = 1
    repaint()
    assert cache.stat().st_mtime_ns == stamp
    movie = job / "export/video.mp4"
    before = digest(movie)
    Image.new("RGB", (60, 30), "blue").save(photo)
    repaint()
    assert digest(movie) != before
    cfg.background_paint = False
    repaint()
    assert Image.open(cache).getpixel((0, 0))[2] >= 250
    cfg.background = "#aABBcc"
    repaint()
    assert set(events) == {"export"}
    events.clear()
    repaint()
    assert not events
    cfg.background = None
    assert repaint()["exports"] == state["exports"]
    assert not movie.exists()
    assert all(digest(path) == value for path, value in files.items())
    assert (
        cli.main(
            [
                "run",
                str(video),
                "--out",
                str(job),
                "--end",
                "0.6",
                "--fps",
                "10",
                "--background",
                str(photo),
                "--no-background-paint",
            ]
        )
        == 0
    )
    assert movie.exists()


def test_video_offsets_and_hold(tmp_path):
    folder = tmp_path / "painted/1"
    folder.mkdir(parents=True)
    image = Image.new("RGBA", (91, 51))
    image.paste("red", (10, 10, 30, 30))
    image.save(folder / "00000.png")
    cfg = Settings(background="#00ff00", hold=2)
    sequence = [(0, -20, 0)] * 2 + [(0, 20, 0)] * 2
    export(tmp_path, cfg, [1], sequence, image.size, lambda *_: None, lambda: False)
    path = tmp_path / "export/video.mp4"
    data = path.read_bytes()
    assert data.index(b"moov") < data.index(b"mdat")
    info = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", path], timeout=10
        )
    )["streams"][0]
    assert (info["codec_name"], info["pix_fmt"]) == ("h264", "yuv420p")
    assert (info["width"], info["height"], info["nb_frames"]) == (132, 52, "4")
    cap = cv2.VideoCapture(str(path))
    for x in (20, 20, 60, 60):
        ok, frame = cap.read()
        assert ok and frame[20, x, 2] > 220 and frame[20, 80 - x, 1] > 220
    cap.release()
