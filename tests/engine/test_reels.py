import json
import wave

import numpy as np
import pytest
from test_engine import video  # noqa: F401

from boyau import sound
from boyau.engine import Engine, Settings
from boyau.media import EngineError, run, source
from boyau.storage import digest, save


@pytest.mark.parametrize(
    "patch",
    [{"repeat": n} for n in (True, 0, 21, 1.5)]
    + [{"aspect": []}, {"aspect": "4:3"}, {"sound": "a.wav"}],
)
def test_invalid(patch):
    with pytest.raises(ValueError):
        Settings.from_dict(patch)


def streams(movie):
    args = sound.reader(movie, "mov", "h264,aac")
    return json.loads(run(["ffprobe", *args, "-show_streams", "-of", "json"]))[
        "streams"
    ]


def test_reels(tmp_path, video):  # noqa: F811
    root = tmp_path / "job"
    cfg = Settings(fps=10, end=0.5, mode="range", background="#112233")
    engine = Engine(root, cfg)
    engine.draft(video)
    engine.finish([1])
    movie = root / "export/video.mp4"
    before = {p: digest(p) for p in movie.parent.iterdir()}
    signature = engine.cache["export"]
    cfg.aspect, cfg.repeat, cfg.sound = "9:16", 3, "source"
    assert "no_audio" in Engine(root, cfg).repaint()["warnings"]
    (v,) = streams(movie)
    assert (v["width"], v["height"], v["nb_frames"]) == (1080, 1920, "15")
    cfg.aspect, cfg.repeat, cfg.sound = None, 1, "none"
    engine = Engine(root, cfg)
    assert "no_audio" not in engine.repaint()["warnings"]
    assert engine.cache["export"] == signature
    assert {p: digest(p) for p in before} == before


def test_audio(tmp_path, video):  # noqa: F811
    wav = tmp_path / "test.wav"
    samples = np.arange(48000)
    tone = np.int16(8000 * np.sin(samples * 0.1))
    tone[:28800] = 0
    with wave.open(str(wav), "wb") as f:
        f.setparams((1, 2, 48000, 0, "NONE", ""))
        f.writeframes(tone.tobytes())
    root = tmp_path / "job"
    cfg = Settings(
        fps=10, start=0.2, end=1.2, background="#112233", repeat=3, sound="source"
    )
    inputs = sound.reader(wav, "wav", "pcm_s16le")
    clip = tmp_path / "clip.mp4"
    run(
        [
            *sound.FF,
            *source(video),
            *inputs,
            "-c:v",
            "libx264",
            "-threads",
            "2",
            *sound.AAC,
            str(clip),
        ]
    )
    engine = Engine(root, cfg)
    engine.draft(clip)
    engine.finish([1])
    engine.data["shot"]["start"] = 2
    engine.data["loops"] = [{"start": 2, "end": 6}]
    save(root / "state.json", engine.data)
    engine.cache.pop("export")
    engine.render([1], engine.cache["loop"])
    movie = root / "export/video.mp4"
    v, a = streams(movie)
    assert v["nb_frames"] == "12"
    assert (a["codec_name"], a["channels"], a["sample_rate"]) == ("aac", 2, "48000")
    assert float(a["duration"]) == pytest.approx(1.2, abs=0.025)
    args = sound.reader(movie, "mov", "h264,aac")
    raw = run([*sound.FF, *args, "-vn", "-ac", "1", "-f", "s16le", "-"])
    levels = np.abs(np.frombuffer(raw, "<i2")[:57600]).reshape(12, -1).mean(1)
    assert min(levels[:9]) > 2000
    assert levels[-1] < levels[0] / 3
    (root / "sound.m4a").write_bytes(sound.normalize(wav, root))
    cfg.sound = "file"
    cfg.repeat = 20
    cfg.mode = "range"
    Engine(root, cfg).repaint()
    v, a = streams(movie)
    assert float(a["duration"]) == pytest.approx(20, abs=0.025)


def test_excessive_audio(tmp_path):
    wav = tmp_path / "long.wav"
    with wave.open(str(wav), "wb") as f:
        f.setparams((1, 1, 8000, 0, "NONE", ""))
        f.writeframes(b"\x80" * (601 * 8000))
    with pytest.raises(EngineError, match="audio"):
        sound.normalize(wav, tmp_path)


def test_cap(tmp_path):
    from PIL import Image

    from boyau.export import export

    folder = tmp_path / "painted/1"
    folder.mkdir(parents=True)
    Image.new("RGBA", (64, 32), "red").save(folder / "00000.png")
    cfg = Settings(fps=1, background="#abcdef", repeat=20)
    export(
        tmp_path, cfg, [1], [(0, 0, 0)] * 4, (64, 32), lambda *_: None, lambda: False
    )
    (v,) = streams(tmp_path / "export/video.mp4")
    assert float(v["duration"]) == 60 and int(v["nb_frames"]) == 60


def test_upload_formats(tmp_path):
    from PIL import Image

    cover = tmp_path / "cover.jpg"
    Image.new("RGB", (40, 40), "red").save(cover)
    wav = tmp_path / "sample.wav"
    with wave.open(str(wav), "wb") as f:
        f.setparams((1, 2, 48000, 0, "NONE", ""))
        f.writeframes(bytes(48000))
    for ext in ("mp3", "m4a", "aac", "ogg", "opus", "flac"):
        src = tmp_path / ("sample." + ext)
        args = sound.reader(wav, "wav", "pcm_s16le")
        if ext == "m4a":
            args += sound.reader(cover, "image2,jpeg_pipe", "mjpeg")
            args += ["-c:v", "copy", "-disposition:v", "attached_pic"]
        run([*sound.FF, *args, "-metadata", "title=private", str(src)])
        data = sound.normalize(src, tmp_path)
        assert b"private" not in data and b"vide" not in data and b"covr" not in data
