"""Painterly brushes on float32 BGR 0..1: flow dabs, curved strokes, watercolor."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

THREADS = max(1, cv2.getNumThreads())


def orientation(image, r):
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, borderType=cv2.BORDER_REFLECT)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, borderType=cv2.BORDER_REFLECT)
    sigma = max(2.0, float(r))
    xx, yy, xy = (
        cv2.GaussianBlur(
            np.atleast_3d(a * b).sum(2), (0, 0), sigma, borderType=cv2.BORDER_REFLECT
        )
        for a, b in ((gx, gx), (gy, gy), (gx, gy))
    )
    # The dominant gradient angle turned by 90 degrees runs along the edge.
    theta = 0.5 * np.arctan2(2 * xy, xx - yy) + np.float32(np.pi / 2)
    anisotropy = np.sqrt((xx - yy) ** 2 + 4 * xy**2) / (xx + yy + 1e-6)
    return np.cos(theta), np.sin(theta), np.clip(anisotropy, 0, 1)


def _disk():
    """Fixed samples of the unit disk and their smooth weights for eight sectors."""
    points = [(0.0, 0.0)]
    for radius, count in ((0.3, 8), (0.63, 16), (0.95, 24)):
        a = np.arange(count) * 2 * np.pi / count
        points += list(zip(radius * np.cos(a), radius * np.sin(a)))
    points = np.float32(points)
    radius = np.hypot(*points.T)
    angle = np.arctan2(points[:, 1], points[:, 0])
    delta = np.angle(np.exp(1j * (angle[:, None] - np.arange(8) * np.pi / 4)))
    weight = np.maximum(0, 1 - (delta / (np.pi * 0.3)) ** 2) ** 2
    weight[0] = 1
    weight /= weight.sum(1, keepdims=True)
    weight *= np.exp(-(radius**2))[:, None]
    weight[weight < 1e-4] = 0
    return points, np.float32(weight / weight.sum(0))


POINTS, WEIGHTS = _disk()


def flow(z, r):
    """Anisotropic Kuwahara filter (Kyprianidis et al. 2009) of BGR + alpha."""
    z = np.ascontiguousarray(z, np.float32)
    h, w = z.shape[:2]
    vx, vy, a = orientation(z[:, :, :3], r)
    sigma = 0.1 * r
    source = cv2.GaussianBlur(z, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    reach = 2.2 * r - 2 * sigma
    major = np.minimum(1.5 * r * (1 + a), reach)
    minor = 1.5 * r / (1 + 1.3 * a)
    ax, ay, bx, by = major * vx, major * vy, -minor * vy, minor * vx
    out = np.empty_like(z)

    def strip(top):
        s = np.s_[top : top + step]
        rows = out[s].shape[0]
        x = np.arange(w, dtype=np.float32)[None]
        y = np.arange(top, top + rows, dtype=np.float32)[:, None]
        total = np.zeros((8, rows, w, 4), np.float32)
        square = np.zeros((8, rows, w), np.float32)
        for (u, v), weights in zip(POINTS, WEIGHTS):
            sample = cv2.remap(
                source,
                x + u * ax[s] + v * bx[s],
                y + u * ay[s] + v * by[s],
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT,
            ).reshape(rows, w, 4)
            power = np.einsum("ijk,ijk->ij", sample, sample)
            for k in np.flatnonzero(weights):
                cv2.scaleAdd(sample, float(weights[k]), total[k], total[k])
                cv2.scaleAdd(power, float(weights[k]), square[k], square[k])
        mixed = np.zeros((rows, w, 4), np.float32)
        norm = np.zeros((rows, w), np.float32)
        for mean, sq in zip(total, square):
            variance = np.maximum(sq - np.einsum("ijk,ijk->ij", mean, mean), 0)
            x2 = (4000 * variance) ** 2
            weight = 1 / (1 + x2 * x2)
            mixed += mean * weight[:, :, None]
            norm += weight
        out[s] = mixed / norm[:, :, None]

    step = max(32, -(-h // (THREADS * 2)))
    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(strip, range(0, h, step)))
    return np.clip(out, 0, 1)


def _radii(r):
    return [max(1.0, k * r) for k in (3.0, 1.7, 1.0)]


def _hash(ids, salt):
    """Uniform 0..1 values that depend only on the persistent id (splitmix64)."""
    with np.errstate(over="ignore"):
        x = np.asarray(ids, np.int64).astype(np.uint64)
        x = x + np.uint64(salt + 1) * np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(40)).astype(np.float32) / (1 << 24)


def seed_grid(shape, r):
    h, w = shape[:2]
    layers = []
    for layer, (radius, spacing) in enumerate(zip(_radii(r), (0.85, 0.8, 0.9))):
        d = max(2.0, radius * spacing)
        nx, ny = int(np.ceil(w / d)), int(np.ceil(h / d))
        j, i = np.divmod(np.arange(nx * ny, dtype=np.int64), max(1, nx))
        ids = (layer << 48) | (j << 24) | i
        jitter = np.stack([_hash(ids, 101), _hash(ids, 102)], 1) - 0.5
        points = (np.stack([i, j], 1) + 0.5 + 0.8 * jitter) * d
        points = np.minimum(points, (w - 1, h - 1))
        layers.append((np.float32(points), ids))
    return layers


def _sample(image, points):
    """Bilinear lookup of an HxW(xC) image at Nx2 points, clamped to its border."""
    h, w = image.shape[:2]
    x = np.clip(points[:, 0], 0, w - 1)
    y = np.clip(points[:, 1], 0, h - 1)
    x0, y0 = x.astype(int), y.astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = x - x0, y - y0
    if image.ndim == 3:
        fx, fy = fx[:, None], fy[:, None]
    top = image[y0, x0] * (1 - fx) + image[y0, x1] * fx
    bottom = image[y1, x0] * (1 - fx) + image[y1, x1] * fx
    return top * (1 - fy) + bottom * fy


def _trace(ref, field, points, ids, step, steps=3):
    """Follow the tangent field both ways from every seed; Nx(2*steps+1)x2."""
    h, w = ref.shape[:2]
    color = _sample(ref, points)
    # Flat places have no orientation: a common diagonal with per-stroke jitter.
    lean = np.float32(-0.9 + 0.9 * (_hash(ids, 1) - 0.5))
    lazy = np.stack([np.cos(2 * lean), np.sin(2 * lean)], 1)

    def direction(p):
        v = _sample(field, p) + 0.25 * lazy
        angle = 0.5 * np.arctan2(v[:, 1], v[:, 0])
        return np.stack([np.cos(angle), np.sin(angle)], 1)

    start = direction(points)
    start *= np.where(start @ np.float32((0.8, -0.6)) < 0, -1, 1)[:, None]
    sides = []
    for sign in (-1, 1):
        p, last = points.copy(), start * sign
        alive = np.ones(len(points), bool)
        path = []
        for _ in range(steps):
            d = direction(p)
            d *= np.where((d * last).sum(1) < 0, -1, 1)[:, None]
            q = p + d * step
            alive &= (q >= 0).all(1) & (q <= (w - 1, h - 1)).all(1)
            alive &= np.abs(_sample(ref, q) - color).mean(1) < 0.065
            p = np.where(alive[:, None], q, p)
            last = d
            path.append(p)
        sides.append(path)
    return np.stack(sides[0][::-1] + [points] + sides[1], 1), start, color


def _layer(canvas, ref, field, detail, points, ids, radius, layer):
    h, w = ref.shape[:2]
    points = np.asarray(points, np.float32).reshape(-1, 2)
    ids = np.asarray(ids, np.int64).reshape(-1)
    keep = np.isfinite(points).all(1)
    keep &= (points >= -radius).all(1) & (points <= (w + radius, h + radius)).all(1)
    if layer and keep.any():
        threshold = (0.009, 0.016)[layer - 1] * (0.6 + 0.8 * _hash(ids, 2))
        keep &= _sample(detail, np.nan_to_num(points)) > threshold
    order = np.flatnonzero(keep)
    order = order[np.lexsort((ids[order], _hash(ids[order], 3 + layer)))]
    if not len(order):
        return
    points, ids = points[order], ids[order]
    path, heading, color = _trace(ref, field, points, ids, radius * 0.7)

    # A short stroke still has to read as a dab, not a dot.
    stretch = heading * (radius * 0.45)
    path = path + stretch[:, None] * np.linspace(-1, 1, path.shape[1])[None, :, None]
    tangent = np.gradient(path, axis=1)
    tangent /= np.linalg.norm(tangent, axis=2, keepdims=True) + 1e-6
    normal = np.stack([-tangent[:, :, 1], tangent[:, :, 0]], 2)

    tone = (_hash(ids, 4) - 0.5)[:, None] * 0.07
    tint = (np.stack([_hash(ids, k) for k in (5, 6, 7)], 1) - 0.5) * 0.028
    base = np.clip(color + tone + tint, 0, 1)
    level = 0.48 + 0.04 * layer + 0.16 * (_hash(ids, 8) - 0.5)
    size = radius * (0.52 + 0.26 * _hash(ids, 9))
    profile = np.float32((0.45, 0.82, 0.98, 1.0, 0.94, 0.76, 0.42))
    half = normal * (size[:, None] * profile)[:, :, None]
    # A ragged contour, as left by separate hairs of the brush.
    ragged = np.stack([_hash(ids, 20 + k) for k in range(14)], 1).reshape(-1, 2, 7)
    ragged = 0.75 + 0.5 * ragged
    left = path + half * ragged[:, 0, :, None]
    right = path - half * ragged[:, 1, :, None]
    ends = tangent[:, [0, -1]] * size[:, None, None] * 0.5
    tip0 = path[:, :1] - ends[:, :1]
    tip1 = path[:, -1:] + ends[:, 1:]
    outline = np.concatenate([tip0, left, tip1, right[:, ::-1]], 1)

    def pixels(a):
        return np.int32(np.rint(a * 16))

    def paints(bgr, height):
        value = np.concatenate([bgr, height[:, None]], 1)
        return np.rint(np.clip(value, 0, 1) * 255).tolist()

    bristles = []
    if radius >= 2:
        for k in range(4 if radius >= 5 else 2):
            offset = (_hash(ids, 40 + k) - 0.5) * 1.5 * size
            line = pixels(path + normal * (offset[:, None] * profile)[:, :, None])
            shade = (_hash(ids, 50 + k) - 0.5) * 0.12
            first = (3 * _hash(ids, 60 + k)).astype(int)
            paint = paints(base + shade[:, None], level + shade * 2)
            bristles.append((line, first.tolist(), paint))
    width = max(1, round(radius * 0.16))
    fills = paints(base, level)
    for i, polygon in enumerate(pixels(outline)):
        cv2.fillPoly(canvas, [polygon], fills[i], cv2.LINE_AA, 4)
        for line, first, paint in bristles:
            piece = line[i, first[i] : first[i] + 5]
            cv2.polylines(canvas, [piece], False, paint[i], width, cv2.LINE_AA, 4)


def strokes(color, r, seeds):
    """Curved brush strokes (Hertzmann 1998), coarse to fine; returns colour, height."""
    color = np.ascontiguousarray(color, np.float32)
    h, w = color.shape[:2]
    soft = cv2.GaussianBlur(color, (0, 0), 0.25 * max(1, r))
    # Local contrast decides where the smaller brushes are worth using.
    residual = np.abs(color - cv2.GaussianBlur(color, (0, 0), 1.2 * max(1, r))).mean(2)
    detail = cv2.GaussianBlur(residual, (0, 0), 0.8 * max(1, r))
    vx, vy, a = orientation(color, r)
    # Double-angle vectors can be interpolated without sign flips.
    field = np.dstack([(vx * vx - vy * vy) * a, 2 * vx * vy * a])

    canvas = np.empty((h, w, 4), np.uint8)
    canvas[:, :, :3] = np.rint(np.clip(soft, 0, 1) * 255)
    canvas[:, :, 3] = 128
    for layer, ((points, ids), radius) in enumerate(zip(seeds, _radii(r))):
        ref = cv2.GaussianBlur(color, (0, 0), max(0.6, radius * 0.18))
        _layer(canvas, ref, field, detail, points, ids, radius, layer)
    out = canvas.astype(np.float32) / 255
    height = out[:, :, 3].copy()
    height[canvas[:, :, 3] == 128] = 0.5
    return out[:, :, :3].copy(), height


@lru_cache(maxsize=32)
def _noise(sigma, seed, size=512):
    """Periodic band-limited noise with zero mean and unit deviation."""
    white = np.random.default_rng(seed).standard_normal((size, size))
    fy, fx = np.fft.fftfreq(size)[:, None], np.fft.rfftfreq(size)[None]
    f2 = fx**2 + fy**2
    low = np.exp(-2 * np.pi**2 * sigma**2 * f2)
    band = low - np.exp(-2 * np.pi**2 * (3 * sigma) ** 2 * f2)
    out = np.fft.irfft2(np.fft.rfft2(white) * band, s=white.shape)
    out = np.float32(out / out.std())
    out.setflags(write=False)
    return out


def watercolor(painted, alpha, r, offset, phase):
    """Pigment density effects of Bousseau et al. 2006."""
    painted = np.ascontiguousarray(painted, np.float32)
    h, w = painted.shape[:2]
    r = max(1, r)
    ox, oy = offset

    def noise(sigma, seed, shift=0):
        tile = _noise(float(sigma), seed)
        y = (np.arange(h) + oy + shift) % len(tile)
        x = (np.arange(w) + ox + shift) % len(tile)
        return tile[y[:, None], x[None]]

    # Paper wobble makes the wash borders irregular.
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    bend = min(0.2 * r, 2.5)
    x = x + bend * noise(0.9 * r + 1, 1) + 0.4 * noise(1.2, 2)
    y = y + bend * noise(0.9 * r + 1, 3) + 0.4 * noise(1.2, 4)

    def warp(a):
        return cv2.remap(a, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    c = warp(painted).reshape(painted.shape)
    a = warp(np.ascontiguousarray(alpha, np.float32)).reshape(h, w)

    # Wet in wet: colour bleeds softly in patches.
    wet = np.clip(noise(4.0 * r, 5) - 0.5, 0, 1)[:, :, None]
    c = c + (cv2.GaussianBlur(c, (0, 0), 0.9 * r).reshape(c.shape) - c) * 0.7 * wet

    soft = cv2.GaussianBlur(c, (0, 0), 0.8).reshape(c.shape)
    gx = cv2.Sobel(soft, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(soft, cv2.CV_32F, 0, 1)
    border = np.sqrt((gx * gx + gy * gy).sum(2)) / 4
    border = cv2.GaussianBlur(np.clip(border * 3 - 0.05, 0, 1), (0, 0), 0.15 * r + 0.5)
    rim = np.clip(2 * (a - cv2.GaussianBlur(a, (0, 0), 0.8 * r + 1)), 0, 1)
    pooled = np.maximum(border, rim)

    turbulence = 0.65 * noise(5.0 * r, 6) + 0.35 * noise(1.6 * r, 7)
    turbulence += 0.15 * noise(2.5 * r, 8, int(phase) * 37)
    grain = noise(1.1, 9) * np.clip(0.5 + 0.6 * noise(2.0 * r, 10), 0, 1)
    density = 1 + 0.24 * turbulence + 0.07 * grain + 1.1 * pooled - 0.28 * (1 - pooled)
    density = np.clip(density, 0.2, 3)[:, :, None]
    out = c - (c - c * c) * (density - 1)
    # Thin washes let the white of the paper through.
    thin = np.clip(-turbulence - 0.2, 0, 1) * (1 - pooled)
    out += (0.97 - out) * 0.18 * thin[:, :, None]
    return np.float32(np.clip(out, 0, 1))
