from zipfile import ZipFile

import pytest
from PIL import Image
from test_engine import video  # noqa: F401

from boyau import herd
from boyau.engine import Engine, Settings
from boyau.storage import digest, load


@pytest.mark.parametrize(
    "patch",
    [{"herd": n} for n in (True, 0, 2.5, 13)]
    + [{"herd_spread": x} for x in (False, -1, 1.1, float("nan"))],
)
def test_validation(patch):
    with pytest.raises(ValueError):
        Settings.from_dict(patch)


def test_herd(tmp_path, video):  # noqa: F811
    root = tmp_path / "job"
    out = root / "export"
    cfg = Settings(
        end=0.6, fps=10, mode="pingpong", hold=3, background="#abcdef", shadow=1
    )
    engine = Engine(root, cfg)
    engine.draft(video)
    engine.finish([1, 2])
    files = {p: digest(p) for p in out.iterdir()}
    assert "copies" not in load(out / "desktop.json")
    events = []

    def repaint():
        return Engine(root, cfg, lambda stage, *a: events.append(stage)).repaint()

    cfg.herd_spread = 1
    repaint()
    assert not events and files == {p: digest(p) for p in files}
    cfg.herd = 5
    repaint()
    assert set(events) == {"export"}
    for name in ("mobile", "desktop"):
        atlas = out / (name + "-0.webp")
        assert digest(atlas) == files[atlas]
        meta = load(out / (name + ".json"))
        copies = meta["copies"]
        assert len(copies) == 5 and meta["hold"] == 3
        assert {c["phase"] for c in copies} == {0, 3, 6, 9}
        assert [c["order"] for c in copies] == list(range(5))
        assert {s["subject"] for s in meta["sprites"]} == {1, 2}
    with ZipFile(out / "frames.zip") as frames:
        for j, name in enumerate(frames.namelist()):
            assert frames.read(name) == frames.read(f"{j - j % 3:05d}.png")
            with Image.open(frames.open(name)) as im:
                assert im.size == (meta["width"], meta["height"])
                x, y, r, b = im.getbbox()
                assert 0 < x < r < im.width and 0 < y < b < im.height
    cfg.herd_spread = 0
    repaint()
    assert load(out / "desktop.json")["width"] < meta["width"]
    archive = digest(out / "frames.zip")
    cfg.shadow = 0
    repaint()
    assert digest(out / "frames.zip") == archive


def test_large_range():
    cfg = Settings(herd=12, herd_spread=1, mode="range")
    size, copies = herd.layout(cfg, [], (4096, 4096), 30)
    assert max(size) == 4096 and all(d % 2 == 0 for d in size)
    for c in copies:
        assert c["phase"] == 0
        for a, d in zip(c["offset"], size):
            assert 0 < a < a + round(4096 * c["scale"]) < d
