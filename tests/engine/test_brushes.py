import cv2
import numpy as np
import pytest

from boyau import brushes


def picture(h=64, w=80):
    rng = np.random.default_rng(1)
    image = cv2.GaussianBlur(rng.random((h, w, 3), np.float32), (0, 0), 2)
    image = np.clip((image - 0.5) * 4 + 0.5, 0, 1)
    cv2.circle(image, (w // 2, h // 2), h // 4, (0.1, 0.5, 0.9), -1)
    return image


def effects(image, r=3):
    alpha = np.ones(image.shape[:2], np.float32)
    z = np.dstack([image, alpha])
    seeds = brushes.seed_grid(image.shape, r)
    return (
        brushes.flow(z, r),
        *brushes.strokes(image, r, seeds),
        brushes.watercolor(image, alpha, r, (0, 0), 0),
    )


@pytest.mark.parametrize("shape", [(6, 6), (64, 80)])
def test_shape_range_determinism_and_untouched_input(shape):
    image = picture(*shape)
    before = image.copy()
    first, second = effects(image), effects(image)
    assert np.array_equal(image, before)
    for a, b, channels in zip(first, second, ((4,), (3,), (), (3,))):
        assert a.shape == (*shape, *channels) and a.dtype == np.float32
        assert np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1
        assert np.array_equal(a, b)


def test_constant_colour():
    z = np.full((24, 24, 4), (0.2, 0.4, 0.6, 1.0), np.float32)
    np.testing.assert_allclose(brushes.flow(z, 4), z, atol=1e-4)
    for out in effects(z[:, :, :3].copy()):
        assert np.isfinite(out).all()


def test_orientation_runs_along_edges_and_flow_keeps_them():
    image = np.zeros((48, 48, 3), np.float32)
    image[:, (np.arange(48) // 8) % 2 == 1] = 1
    vx, vy, anisotropy = brushes.orientation(image, 3)
    assert np.abs(vy).min() > 0.99 and np.abs(vx).max() < 0.01
    assert anisotropy.min() > 0.9
    z = np.dstack([image, np.ones((48, 48), np.float32)])
    np.testing.assert_allclose(brushes.flow(z, 3), z, atol=0.05)


def test_strokes_follow_ids_not_positions_or_order():
    image = picture()
    seeds = brushes.seed_grid(image.shape, 3)
    painted, _ = brushes.strokes(image, 3, seeds)

    def change(other):
        return np.abs(brushes.strokes(image, 3, other)[0] - painted).mean()

    assert change([(p[::-1], i[::-1]) for p, i in seeds]) == 0
    moved = change([(p + 0.3, i) for p, i in seeds])
    renamed = change([(p, i + 12345) for p, i in seeds])
    assert moved < 0.5 * renamed


def test_empty_and_outside_seeds():
    image = picture()
    empty = (np.zeros((0, 2), np.float32), np.zeros(0, np.int64))
    outside = (np.float32([[-999, 5], [5, 999], [np.nan, 1]]), np.arange(3))
    a, height = brushes.strokes(image, 3, [empty] * 3)
    b, _ = brushes.strokes(image, 3, [outside] * 3)
    assert np.array_equal(a, b) and np.all(height == 0.5)


def test_watercolor_is_seamless_between_tiles():
    image = picture(128, 160)
    alpha = np.zeros((128, 160), np.float32)
    cv2.circle(alpha, (80, 64), 50, 1, -1)
    whole = brushes.watercolor(image, alpha, 3, (7, 9), 2)
    part = brushes.watercolor(image[:, 30:], alpha[:, 30:], 3, (37, 9), 2)
    np.testing.assert_allclose(part[:, 32:-32], whole[:, 62:-32], atol=0.02)
