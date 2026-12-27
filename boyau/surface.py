"""Material, ink, ornament and line wobble laid over painted frames."""

from functools import cache

import cv2
import numpy as np

SEED = 1917
LUMA = cv2.COLOR_BGR2GRAY


def _key(scale):
    return max(0.2, round(float(scale), 1))


def _sample(tile, shape, offset):
    ys = (np.arange(shape[0]) + round(float(offset[1]))) % tile.shape[0]
    xs = (np.arange(shape[1]) + round(float(offset[0]))) % tile.shape[1]
    return tile.take(ys, axis=0).take(xs, axis=1)


def _bend(tile, shape, offset, drift):
    # The same lookup, with a smooth shift per pixel: cloth that moves with the body.
    h, w = tile.shape[:2]
    yy, xx = np.indices(shape, np.float32)
    x = np.mod(xx + round(float(offset[0])) + drift[:, :, 0], w)
    y = np.mod(yy + round(float(offset[1])) + drift[:, :, 1], h)
    parts = [
        np.atleast_3d(
            cv2.remap(tile[..., k : k + 4], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        )
        for k in range(0, tile.shape[2], 4)
    ]
    return np.concatenate(parts, 2)


def _noise(size, lo, hi, seed, angle=0.0, stretch=1.0):
    # Periodic band-limited noise with unit deviation; lo and hi are wavelengths in px.
    white = np.random.default_rng([SEED, seed]).standard_normal((size, size))
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.rfftfreq(size)[None]
    u = fx * np.cos(angle) + fy * np.sin(angle)
    v = fy * np.cos(angle) - fx * np.sin(angle)
    f = np.hypot(u * stretch, v)
    band = np.exp(-((f * lo) ** 2)) * (1 - np.exp(-((f * hi) ** 2)))
    out = np.fft.irfft2(np.fft.rfft2(white) * band, s=white.shape)
    return np.float32(out / (out.std() + 1e-9))


def _relief(height):
    # Slope facing the upper-left light, on a wrapping tile.
    p = np.pad(height, 1, mode="wrap")
    return (p[2:, 2:] - p[:-2, :-2]) * 0.5


def _unit(a):
    a = a - a.mean()
    return np.float32(a / (a.std() + 1e-9))


@cache
def _paper(s):
    n = round(384 * s)
    h = _noise(n, 3 * s, 11 * s, 1) + 0.45 * _noise(n, 8 * s, 30 * s, 2)
    # Cold press: rounded bumps separated by narrow pits.
    h = np.tanh(h * 1.2)
    return _unit(_relief(h) + 0.25 * h)


@cache
def _canvas(s):
    threads = 64
    n = round(threads * 5.4 * s)
    u = np.arange(n, dtype=np.float32) * threads / n
    x, y = np.meshgrid(u, u)
    # Hand-woven cloth: the threads wander.
    x = (x + 0.16 * _noise(n, 14 * s, 60 * s, 12)) % threads
    y = (y + 0.16 * _noise(n, 14 * s, 60 * s, 13)) % threads
    i, j = x.astype(int) % threads, y.astype(int) % threads
    fx, fy = x % 1, y % 1
    rng = np.random.default_rng([SEED, 3])
    thick = rng.uniform(0.75, 1.15, (2, threads)).astype(np.float32)
    warp = np.sin(np.pi * fx) ** 0.6 * (0.55 + 0.45 * np.sin(np.pi * fy)) * thick[0, i]
    weft = np.sin(np.pi * fy) ** 0.6 * (0.55 + 0.45 * np.sin(np.pi * fx)) * thick[1, j]
    top = (i + j) % 2 == 0
    h = np.where(top, warp, 0.82 * weft) + 0.08 * _noise(n, 2 * s, 9 * s, 4)
    h = cv2.GaussianBlur(np.float32(h), (3, 3), 0.55)
    return _unit(_relief(h) + 0.35 * (h - h.mean()))


@cache
def _grain(s):
    n = round(512 * s)
    return _noise(n, 1.3 * s, 5 * s, 5)


@cache
def _bristle(s):
    n = round(384 * s)
    a = _noise(n, 2.2 * s, 22 * s, 6, angle=0.7, stretch=6.0)
    b = _noise(n, 2.2 * s, 22 * s, 7, angle=-0.35, stretch=6.0)
    mix = np.clip(0.5 + _noise(n, 30 * s, 90 * s, 8), 0, 1)
    return a * mix + b * (1 - mix)


@cache
def _felt(s):
    n = round(384 * s)
    rng = np.random.default_rng([SEED, 9])
    big = 2 * n
    layer = np.full((big, big), 128, np.uint8)
    t = np.linspace(0, 1, 9)[:, None]
    margin = int(40 * s)
    for _ in range(3000):
        p = rng.uniform(0, big, 2)
        angle = rng.uniform(0, 2 * np.pi)
        length = rng.uniform(12, 36) * s * 2
        d = np.array([np.cos(angle), np.sin(angle)])
        bend = np.array([-d[1], d[0]]) * rng.uniform(-0.45, 0.45) * length
        pts = p + d * length * t + bend * 4 * t * (1 - t)
        tone = int(rng.choice([55, 85, 175, 200, 225]))
        for dx in (-big, 0, big):
            for dy in (-big, 0, big):
                q = pts + (dx, dy)
                if (q.max(0) < -margin).any() or (q.min(0) > big + margin).any():
                    continue
                line = np.int32(q * 4)
                cv2.polylines(
                    layer, [line], False, tone, max(1, round(2.4 * s)), cv2.LINE_AA, 2
                )
    fibres = cv2.resize(layer, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)
    clumps = _noise(n, 5 * s, 26 * s, 10)
    return _unit(_unit(fibres) + 0.55 * clumps + 0.25 * _noise(n, 1.5 * s, 4 * s, 11))


def texture(bgr, kind, amount, offset, scale, phase, height=None):
    if amount <= 0:
        return bgr
    a = float(min(amount, 1))
    s = _key(scale)
    lum = cv2.cvtColor(bgr, LUMA)
    mid = 0.35 + 0.65 * 4 * lum * (1 - lum)
    if kind == "paper":
        t = _sample(_paper(s), lum.shape, offset)
        out = bgr + (a * 0.075 * t * mid)[..., None]
    elif kind == "canvas":
        t = _sample(_canvas(s), lum.shape, offset)
        out = bgr + (a * 0.065 * t * (0.45 + 0.55 * mid))[..., None]
    elif kind == "grain":
        jump = np.random.default_rng([SEED, int(phase) % 2**32]).integers(0, 4096, 2)
        t = _sample(_grain(s), lum.shape, (offset[0] + jump[0], offset[1] + jump[1]))
        out = bgr + (a * 0.07 * t * mid)[..., None]
    elif kind == "impasto":
        out = _impasto(bgr, lum, a, offset, s, height)
    elif kind == "felt":
        t = np.clip(_sample(_felt(s), lum.shape, offset), -2.5, 2.5)
        soft = bgr + (cv2.GaussianBlur(bgr, (0, 0), 1.2 * s) - bgr) * (0.7 * a)
        # Wool is matte: flatten the extremes a little around the middle.
        soft += (0.5 - soft) * (0.06 * a)
        out = soft + (a * 0.06 * t * (0.55 + 0.45 * mid))[..., None]
    else:
        raise ValueError(f"unknown texture: {kind}")
    return np.clip(out, 0, 1).astype(bgr.dtype)


def _impasto(bgr, lum, a, offset, s, height):
    detail = cv2.GaussianBlur(lum, (0, 0), 1.1 * s) - cv2.GaussianBlur(
        lum, (0, 0), min(7 * s, 11)
    )
    h = 7.0 * detail + 0.22 * _sample(_bristle(s), lum.shape, offset)
    if height is not None:
        h = h + 3.0 * (cv2.GaussianBlur(height, (0, 0), 0.8 * s) - 0.5)
    dx = cv2.Sobel(h, cv2.CV_32F, 1, 0, scale=0.125)
    dy = cv2.Sobel(h, cv2.CV_32F, 0, 1, scale=0.125)
    slope = np.clip((dx + dy) * s, -1, 1)
    # Specular: only slopes near the mirror angle of the light catch it.
    spec = np.exp(-(((slope - 0.38) / 0.16) ** 2)) - 0.004
    shade = a * (0.34 * slope)[..., None]
    out = bgr * (1 + shade) + 0.3 * shade
    return out + (a * 0.11 * np.clip(spec, 0, 1) * (0.3 + lum))[..., None]


def _smooth(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def _nib(field):
    # A broad nib: strokes swell on edges facing one diagonal and thin on the other.
    soft = cv2.GaussianBlur(field, (0, 0), 3)
    dx = cv2.Sobel(soft, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(soft, cv2.CV_32F, 0, 1)
    return 0.5 + 0.5 * (0.6 * dx + 0.8 * dy) / (cv2.magnitude(dx, dy) + 1e-4)


def outline(bgr, source, alpha, amount, r, ink):
    if amount <= 0:
        return bgr
    r = float(np.clip(r, 1, 32))
    lum = cv2.cvtColor(source.astype(np.float32), LUMA)
    if source.dtype == np.uint8:
        lum /= 255
    lum = cv2.bilateralFilter(cv2.medianBlur(lum, 3), 7, 0.12, 3)
    sigma = 0.75 + 0.22 * np.sqrt(r)

    def dog(width):
        fine = cv2.GaussianBlur(lum, (0, 0), width)
        return cv2.GaussianBlur(lum, (0, 0), 1.6 * width) - fine

    # Fine texture cancels out at this width, so only real forms pass the gate.
    coarse = cv2.GaussianBlur(lum, (0, 0), 1.2 + sigma)
    grad = cv2.magnitude(
        cv2.Sobel(coarse, cv2.CV_32F, 1, 0, scale=0.125),
        cv2.Sobel(coarse, cv2.CV_32F, 0, 1, scale=0.125),
    )
    gate = _smooth(grad, 0.012, 0.035)
    nib = _nib(coarse)
    thin = _smooth(dog(sigma), 0.018, 0.042)
    thick = _smooth(dog(sigma * 1.6), 0.035, 0.075)
    edges = np.maximum(thin, thick * nib) * gate
    edges = _smooth(cv2.GaussianBlur(edges, (0, 0), 0.8), 0.25, 0.85)

    a = alpha.astype(np.float32)
    inside = _smooth(a, 0.3, 0.7)
    width = max(1, round(sigma))
    rims = []
    for w in (width, width + 1):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * w + 1,) * 2)
        rims.append(inside - cv2.erode(inside, kernel))
    # Source edges next to the silhouette would double the contour.
    clear = cv2.erode(inside, np.ones((2 * width + 7,) * 2, np.uint8))
    rim = rims[0] + (rims[1] - rims[0]) * _nib(a)
    rim = np.clip(cv2.GaussianBlur(np.float32(rim), (0, 0), 0.6), 0, 1) * _smooth(
        a, 0, 0.5
    )
    line = np.maximum(edges * clear, rim) * min(float(amount), 1.0)
    line = line[..., None]
    out = bgr * (1 - line) + np.float32(ink) * line
    return np.clip(out, 0, 1).astype(bgr.dtype)


def _stroke(canvas, points, widths):
    for (x, y), w in zip(points, widths):
        cv2.circle(
            canvas,
            (round(float(x) * 16), round(float(y) * 16)),
            round(float(w) * 16),
            255,
            -1,
            cv2.LINE_8,
            4,
        )


def _bezier(a, b, c, d, n=160):
    t = np.linspace(0, 1, n)[:, None]
    u = 1 - t
    return (
        u**3 * np.array(a)
        + 3 * u * u * t * np.array(b)
        + 3 * u * t * t * np.array(c)
        + t**3 * np.array(d)
    )


def _curl(start, centre, turns, n=300):
    # Spiral from `start` winding clockwise (on screen) into `centre`.
    v = np.subtract(start, centre)
    t = np.linspace(0, 1, n)
    angle = np.arctan2(v[1], v[0]) + t * turns * 2 * np.pi
    radius = np.hypot(*v) * (1 - 0.78 * t)
    return np.c_[np.cos(angle), np.sin(angle)] * radius[:, None] + centre


def _horns(size):
    # Right half of one қошқар мүйіз in a unit square, mirrored about x = 0.5.
    half = np.zeros((size, size), np.uint8)
    k = size

    def draw(path, w0, w1):
        _stroke(half, path * k, np.linspace(w0, w1, len(path)) * k)

    # Horn: rises from the stem, arches out and rolls down into a spiral.
    draw(_bezier((0.51, 0.70), (0.51, 0.34), (0.56, 0.17), (0.73, 0.17)), 0.036, 0.056)
    draw(_curl((0.73, 0.17), (0.73, 0.36), 1.3), 0.056, 0.025)
    # Stem foot with a small back-curled shoot.
    draw(_bezier((0.50, 0.93), (0.50, 0.85), (0.50, 0.78), (0.51, 0.70)), 0.05, 0.036)
    draw(_bezier((0.51, 0.80), (0.56, 0.68), (0.65, 0.66), (0.70, 0.71)), 0.028, 0.034)
    draw(_curl((0.70, 0.71), (0.68, 0.78), 1.0), 0.034, 0.018)
    # Bud between the horns.
    bud = np.array([(0.5, 0.07), (0.545, 0.16), (0.5, 0.27), (0.455, 0.16)]) * k
    cv2.fillPoly(half, [np.int32(bud)], 255)
    right = half.copy()
    right[:, : size // 2] = 0
    return np.maximum(right, right[:, ::-1])


@cache
def _carpet(s):
    # Upright motifs in rows, inverted ones filling the half-drop between them.
    n = 2 * round(75 * s)
    big = 4 * n
    one = _horns(int(big * 0.74))
    m = one.shape[0]
    tile = np.zeros((big, big), np.uint8)

    def place(motif, cx, cy):
        ys = (np.arange(m) + cy - m // 2) % big
        xs = (np.arange(m) + cx - m // 2) % big
        tile[np.ix_(ys, xs)] = np.maximum(tile[np.ix_(ys, xs)], motif)

    place(one, big // 4, big // 4)
    place(one[::-1], 3 * big // 4, 3 * big // 4)
    for cx, cy in ((3 * big // 4, big // 4), (big // 4, 3 * big // 4)):
        d = big // 22
        diamond = np.int32([(cx, cy - d), (cx + d, cy), (cx, cy + d), (cx - d, cy)])
        cv2.fillPoly(tile, [diamond], 255)

    wide = np.pad(tile, big // 4, mode="wrap")
    mask = cv2.resize(wide, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    mask = mask.astype(np.float32) / 255

    # Running stitch just inside each applique edge.
    dist = cv2.distanceTransform(np.uint8(wide > 127), cv2.DIST_L2, 5)
    inner = np.uint8(dist > 9 * s)
    contours = cv2.findContours(inner, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
    stitch = np.zeros_like(wide)
    dash = max(4, round(14 * s))
    for c in contours:
        for i in range(0, len(c) - dash, int(dash * 1.8)):
            cv2.polylines(
                stitch, [c[i : i + dash]], False, 255, max(2, round(4 * s)), cv2.LINE_AA
            )
    stitch = cv2.resize(stitch, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    stitch = stitch.astype(np.float32) / 255

    # Bevel and cast shadow, lit from the upper left.
    soft = cv2.GaussianBlur(mask, (0, 0), 0.9 * s)
    d = max(1, round(1.5 * s))
    towards = np.roll(soft, (d, d), (0, 1))
    away = np.roll(soft, (-d, -d), (0, 1))
    high = np.clip(mask - towards, 0, 1)
    low = np.clip(mask - away, 0, 1)
    drop = np.roll(soft, (2 * d, 2 * d), (0, 1)) * (1 - mask)
    maps = np.dstack([mask, high, low, drop, stitch])
    q = (len(maps) - n) // 2
    return np.float32(maps[q : q + n, q : q + n])


def ornament(bgr, amount, offset, scale, accent, drift=None):
    if amount <= 0:
        return bgr
    a = float(min(amount, 1))
    tile = _carpet(_key(scale))
    if drift is None:
        maps = _sample(tile, bgr.shape[:2], offset)
    else:
        maps = _bend(tile, bgr.shape[:2], offset, drift)
    mask, high, low, drop, stitch = (maps[..., i : i + 1] for i in range(5))
    lum = cv2.cvtColor(bgr, LUMA)[..., None]
    tint = np.float32(accent)
    # Follow the body's shading so folds and volume show through the cloth.
    cloth = tint * (0.3 + 1.15 * lum)
    cloth += (1 - cloth) * (0.45 * high + 0.4 * stitch * (0.35 + lum))
    cloth *= 1 - 0.45 * low
    base = bgr * (1 - 0.35 * a * drop)
    out = base + (cloth - base) * (mask * a)
    return np.clip(out, 0, 1).astype(bgr.dtype)


def boil(bgra, amount, reach, phase):
    shift = float(amount) * float(reach)
    if shift <= 0:
        return bgra
    h, w = bgra.shape[:2]
    cell = 40
    rng = np.random.default_rng([SEED, int(phase) % 2**32])
    grid = rng.uniform(-1, 1, (h // cell + 4, w // cell + 4, 2)).astype(np.float32)
    field = cv2.resize(grid, None, fx=cell, fy=cell, interpolation=cv2.INTER_CUBIC)
    y0, x0 = rng.integers(cell, 2 * cell, 2)
    field = np.clip(field[y0 : y0 + h, x0 : x0 + w] * (1.3 * shift), -shift, shift)
    mx = field[..., 0] + np.arange(w, dtype=np.float32)
    my = field[..., 1] + np.arange(h, dtype=np.float32)[:, None]
    pre = bgra.astype(np.float32)
    pre[..., :3] *= pre[..., 3:] / 255
    moved = cv2.remap(pre, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    moved[..., :3] *= 255 / np.maximum(moved[..., 3:], 1e-3)
    return np.uint8(np.clip(moved, 0, 255) + 0.5)
