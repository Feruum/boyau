"""Effects through the whole engine: defaults untouched, time is respected."""

import io
import json
from itertools import pairwise

import cv2
import numpy as np
import pytest
from PIL import Image
from test_engine import video  # noqa: F401

from boyau import loops, paint
from boyau.engine import Engine, EngineError, Settings, preview
from boyau.presets import PRESETS
from boyau.temporal import Clip


def scene(i, noise=0):
    """A textured disc moving 3 px per frame."""
    rng = np.random.default_rng(1)
    skin = cv2.GaussianBlur(rng.integers(0, 255, (60, 60, 3), np.uint8), (0, 0), 3)
    image = np.full((120, 200, 3), 90, np.uint8)
    mask = np.zeros((120, 200), np.uint8)
    x = 20 + 3 * i
    disc = cv2.circle(np.zeros((60, 60), np.uint8), (30, 30), 26, 255, -1)
    image[30:90, x : x + 60][disc > 0] = cv2.normalize(skin, None, 0, 255, 32)[disc > 0]
    mask[30:90, x : x + 60] = disc
    if noise:
        grain = np.random.default_rng(100 + i).normal(0, noise, image.shape)
        image = np.uint8(np.clip(image + grain, 0, 255))
    return image, mask


def clip(n=6, noise=0):
    frames = [scene(i, noise) for i in range(n)]
    return Clip(n, lambda i: frames[i][0], lambda i, sid: frames[i][1], 3)


def test_steady_removes_noise_and_follows_motion():
    noisy, clean = clip(noise=12), scene(3)
    inner = cv2.erode(clean[1], np.ones((9, 9), np.uint8)) > 0

    def error(image):
        return np.abs(image.astype(float) - clean[0])[inner].mean()

    assert noisy.steady(3, 0) is noisy.image(3)
    assert error(noisy.steady(3, 1)) < 0.75 * error(noisy.image(3))


def test_strokes_ride_the_hero_and_keep_ids():
    c = clip()
    seeds = c.seeds(1)
    for before, after in pairwise(seeds):
        for (p, ids), (q, names) in zip(before, after):
            assert len(set(names)) == len(names)
            common, a, b = np.intersect1d(ids, names, return_indices=True)
            assert len(common) > 0.5 * len(ids)
            on_hero = c.mask(0, 1)[tuple(np.int32(p[a]).T[::-1])] > 0
            if on_hero.sum() > 5 and before is seeds[0]:
                assert abs(np.median((q[b] - p[a])[on_hero][:, 0]) - 3) < 1
    again = clip().seeds(1)
    assert all(
        np.array_equal(x[0], y[0]) for s, t in zip(seeds, again) for x, y in zip(s, t)
    )


@pytest.mark.parametrize("hold", [2, 3])
def test_hold(hold):
    found = [{"start": 2, "end": 9}]
    centers = [(i * 4, 0) for i in range(12)]
    ones = loops.sequence(12, "loop", found, 0, centers)
    held = loops.sequence(12, "loop", found, 0, centers, hold)
    assert len(held) == len(ones)
    assert held == [ones[j - j % hold] for j in range(len(ones))]


@pytest.mark.parametrize("name", list(PRESETS))
def test_looks_keep_the_cutout_and_have_no_seams(name, monkeypatch):
    image, mask = scene(0)
    cfg = Settings(style=name, **PRESETS[name]["look"])
    cfg.boil = 0
    whole = paint.paint(image, mask, cfg, [0, 255])
    assert whole[60, 50, 3] == 255 and whole[5, 5, 3] == 0
    plain = paint.paint(image, mask, Settings(style=name), [0, 255])
    assert not np.array_equal(whole, plain)


def test_tiles_agree():
    # Wider than one tile: the seam at x = 896 must not show.
    ramp = np.linspace(60, 200, 1100, dtype=np.uint8)
    image = np.repeat(np.tile(ramp, (90, 1))[..., None], 3, 2)
    mask = np.full((90, 1100), 255, np.uint8)
    for name in PRESETS:
        cfg = Settings(style=name, **PRESETS[name]["look"])
        cfg.boil = 0
        gray = paint.paint(image, mask, cfg, [0, 255])[:, :, :3].astype(float).mean(2)
        steps = np.abs(np.diff(gray, axis=1)).mean(0)
        assert steps[888:904].max() < 1.6 * np.percentile(steps[700:1000], 95) + 1


def test_job_with_effects(tmp_path, video):  # noqa: F811
    job = tmp_path / "job"
    base = {"fps": 10, "end": 0.8, "mode": "pingpong"}
    e = Engine(job, Settings(**base))
    e.draft(video)
    with pytest.raises(EngineError):
        preview(job, Settings(), [1], 99)
    files = sorted(p for p in job.rglob("*") if p.is_file())
    look = Settings(**base, **PRESETS["night"]["look"] | {"boil": 0.5, "ornament": 0.5})
    shown = Image.open(io.BytesIO(preview(job, look, [1, 2], 2)))
    assert shown.size == (160, 96) and shown.getextrema()[3] == (0, 255)
    assert files == sorted(p for p in job.rglob("*") if p.is_file())
    e.finish([1, 2])
    plain = (job / "painted/1/00003.png").read_bytes()
    Engine(job, look).repaint()
    fancy = (job / "painted/1/00003.png").read_bytes()
    assert fancy != plain
    # A single frame painted again later is the same drawing.
    (job / "painted/1/00003.png").unlink()
    Engine(job, look).repaint()
    assert (job / "painted/1/00003.png").read_bytes() == fancy
    # Holding changes the export only, and a repeated drawing is stored once.
    events = []
    look.hold = 2
    state = Engine(job, look, progress=lambda *a: events.append(a[0])).repaint()
    assert set(events) == {"export"}
    doc = json.loads((job / "export/desktop.json").read_text())
    assert doc["frames"][:4] == [0, 0, 2, 2]
    assert len(doc["sprites"]) == 2 * len(doc["frames"])
    places = {(s["subject"], s["page"], *s["rect"]) for s in doc["sprites"]}
    assert len(places) == 2 * len(set(doc["frames"]))
    assert state["exports"]
    Engine(job, Settings(**base)).repaint()
    assert (job / "painted/1/00003.png").read_bytes() == plain


def test_ornament_moves_with_the_hero():
    c = clip(8)
    fields = c.drifts(1)
    assert len(fields) == 8 and not fields[0].any()
    # The disc moves as a whole, so its cloth stays in its rigid place.
    assert all(np.abs(f[30:90:2, 40:60]).max() < 4 for f in fields)
    image, mask = scene(0)
    cfg = Settings(style="gold", ornament=1.0)
    flat = paint.Place(size=60)
    zero = paint.Place(size=60, drift=np.zeros((60, 100, 2), np.float16))
    slid = paint.Place(size=60, drift=np.full((60, 100, 2), 9, np.float16))
    a, b, d = (paint.paint(image, mask, cfg, [0, 255], p) for p in (flat, zero, slid))
    assert np.abs(a.astype(int) - b).max() <= 2
    assert not np.array_equal(a, d) and np.array_equal(a[:, :, 3], d[:, :, 3])


def test_light_opens_a_dark_hero_only():
    image, mask = scene(0)

    def shown(picture, light):
        gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([gray], [0], mask, [256], [0, 256]).ravel()
        cfg = Settings(style="ink", light=light)
        painted = paint.paint(picture, mask, cfg, paint.levels(hist))
        return painted[mask > 0][:, :3].mean()

    dark = np.uint8(image * 0.35)
    dark[30:36] = 250  # a bright rim, as against the sun
    assert shown(dark, 1.0) > 1.1 * shown(dark, 0)
    bright = np.uint8(160 + image * 0.35)
    bright[80:90] = 5
    assert shown(bright, 1.0) == shown(bright, 0)
