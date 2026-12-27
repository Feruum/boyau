import numpy as np
import pytest

from boyau import surface

KINDS = ("paper", "canvas", "grain", "impasto", "felt")
INK = (0.05, 0.04, 0.08)
ACCENT = (0.1, 0.2, 0.7)


def picture(h=200, w=240):
    y, x = np.mgrid[:h, :w].astype(np.float32)
    base = 0.5 + 0.25 * np.sin(x / 17) * np.cos(y / 23)
    out = np.dstack([base * 0.8, base, base * 1.1]).astype(np.float32)
    out[60:140, 80:160] *= 0.4
    return out


def disc(h=200, w=240):
    y, x = np.mgrid[:h, :w]
    return (np.hypot(x - w / 2, y - h / 2) < min(h, w) / 3).astype(np.float32)


def effects():
    calls = {
        k: lambda a, o=(0, 0), k=k: surface.texture(a, k, 0.8, o, 1.0, 2) for k in KINDS
    }
    calls["ornament"] = lambda a, o=(0, 0): surface.ornament(a, 0.8, o, 1.0, ACCENT)
    return calls


@pytest.mark.parametrize("name", effects())
def test_pattern_shape_range_determinism(name):
    fx = effects()[name]
    for image in (picture(), picture()[:6, :6]):
        before = image.copy()
        out = fx(image)
        assert out.shape == image.shape and out.dtype == np.float32
        assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1
        assert np.array_equal(out, fx(image))
        assert np.array_equal(image, before)
    assert np.abs(fx(picture()) - picture()).max() > 0.01


@pytest.mark.parametrize("name", effects())
def test_pattern_is_seamless_across_crops(name):
    fx = effects()[name]
    image = picture()
    whole = fx(image, (11, 7))
    crop = fx(image[30:190, 40:220], (11 + 40, 7 + 30))
    np.testing.assert_allclose(crop[48:-48, 48:-48], whole[78:142, 88:172], atol=2e-3)


@pytest.mark.parametrize("kind", KINDS)
def test_texture_keeps_mean_brightness(kind):
    flat = np.full((384, 384, 3), 0.5, np.float32)
    out = surface.texture(flat, kind, 1, (0, 0), 1.0, 0)
    assert abs(out.mean() - 0.5) < 0.02


def test_only_grain_follows_phase():
    image = picture()
    for kind in KINDS:
        a, b = (surface.texture(image, kind, 1, (0, 0), 1.0, p) for p in (0, 1))
        assert np.array_equal(a, b) == (kind != "grain")


def test_zero_amount_is_identity():
    image, alpha = picture(), disc()
    bgra = np.dstack([np.uint8(image * 255), np.uint8(alpha * 255)])
    for kind in KINDS:
        assert surface.texture(image, kind, 0, (0, 0), 1.0, 0) is image
    assert surface.outline(image, image, alpha, 0, 4, INK) is image
    assert surface.ornament(image, 0, (0, 0), 1.0, ACCENT) is image
    assert surface.boil(bgra, 0, 6, 1) is bgra


def test_outline_marks_borders_but_not_flat_colour():
    flat = np.full((100, 100, 3), 0.6, np.float32)
    solid = np.ones((100, 100), np.float32)
    assert np.allclose(surface.outline(flat, flat, solid, 1, 4, INK), flat)
    step = flat.copy()
    step[:, :50] = 0.15
    out = surface.outline(step, step, solid, 1, 4, INK)
    assert (step - out)[:, 40:60].max() > 0.05
    assert np.allclose(out[:, 70:], step[:, 70:])
    rim = surface.outline(flat, flat, disc(100, 100), 1, 4, INK)
    changed = np.abs(rim - flat).sum(2) > 0.3
    assert changed.any() and changed[disc(100, 100) == 0].mean() < 0.01
    assert not changed[45:55, 45:55].any()


def test_outline_is_local_and_handles_tiny_images():
    image, alpha = picture(), disc()
    whole = surface.outline(image, image, alpha, 1, 32, INK)
    part = np.s_[20:180, 30:210]
    crop = surface.outline(image[part], image[part], alpha[part], 1, 32, INK)
    np.testing.assert_allclose(crop[48:-48, 48:-48], whole[68:132, 78:162], atol=2e-3)
    tiny = surface.outline(image[:6, :6], image[:6, :6], alpha[:6, :6], 1, 1, INK)
    assert tiny.shape == (6, 6, 3) and np.isfinite(tiny).all()


def test_boil_moves_by_phase():
    bgra = np.zeros((120, 160, 4), np.uint8)
    bgra[30:90, 40:120] = (200, 180, 160, 255)
    before = bgra.copy()
    a, b = surface.boil(bgra, 1, 5, 1), surface.boil(bgra, 1, 5, 2)
    assert a.shape == bgra.shape and a.dtype == np.uint8
    assert np.array_equal(a, surface.boil(bgra, 1, 5, 1))
    assert not np.array_equal(a, b) and not np.array_equal(a, bgra)
    assert np.array_equal(bgra, before)
    # No dark fringe, and nothing travels further than the reach.
    assert a[..., 0][a[..., 3] > 16].min() >= 195
    assert not a[:24, :, 3].any()
    assert surface.boil(bgra[:6, :6], 1, 5, -1).shape == (6, 6, 4)
