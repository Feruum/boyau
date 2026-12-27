"""Dabs, then colour, then surface. One tonal mapping per track."""

from dataclasses import dataclass
from math import ceil

import cv2
import numpy as np

from . import brushes, surface
from .presets import PRESETS


def levels(hist):
    cdf = hist.cumsum()
    if not cdf[-1]:
        return [0, 255, 128]
    lo, hi = np.searchsorted(cdf, cdf[-1] * np.array([0.02, 0.98]))
    middle = int(np.searchsorted(cdf, cdf[-1] / 2))
    return [
        int(min(lo, hi - 36).clip(0)),
        int(max(hi, lo + 36).clip(max=255)),
        middle,
    ]


def tone(l, lo, hi):
    x = np.clip((l * 255 - lo) / max(1, hi - lo), 0, 1)
    return 0.68 * x**0.81 + 0.32 * l


def lift(x, settings, bounds):
    """Open up a hero filmed against the light: its usual tone goes to the middle."""
    usual = float(tone(np.float32(bounds[2] / 255), *bounds[:2]))
    if not 0 < usual < 0.5:
        return x
    curve = max(0.35, np.log(0.5) / np.log(usual))
    return np.clip(x, 0, 1) ** float(1 + (curve - 1) * settings.light)


def fill(image, alpha):
    # Extend interior colors under transparent pixels before filtering.
    solid = (alpha > 0.88).astype(np.float32)
    if not solid.any():
        solid = (alpha > 0).astype(np.float32)
    rgb = image * solid[:, :, None]
    out = rgb.copy()
    missing = solid == 0
    for r in (2, 5, 13, 32, 64):
        size = (2 * r + 1,) * 2
        weight = cv2.blur(solid, size)
        valid = missing & (weight > 0.01)
        out[valid] = cv2.blur(rgb, size)[valid] / weight[valid, None]
        missing[valid] = False
        if not missing.any():
            break
    return out


def kuwahara(image, r):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    best = np.full(gray.shape, np.inf, np.float32)
    out = np.empty_like(image)
    for x, y in ((0, 0), (0, r), (r, 0), (r, r)):

        def avg(a, x=x, y=y):
            return cv2.boxFilter(
                a, -1, (r + 1, r + 1), anchor=(x, y), borderType=cv2.BORDER_REFLECT
            )

        variance = avg(gray * gray) - avg(gray) ** 2
        update = variance < best
        cv2.copyTo(avg(image), update.astype(np.uint8), out)
        np.minimum(best, variance, out=best)
    return out


def grade(c, settings, bounds):
    l = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    x = tone(l, *bounds[:2])
    if settings.light and len(bounds) > 2:
        x = lift(x, settings, bounds)
    x = np.clip((x - 0.5) * settings.contrast + 0.5, 0, 1)
    colors = settings.palette or PRESETS[settings.style]["palette"]
    lut = np.array([list(bytes.fromhex(v[1:]))[::-1] for v in colors], np.float32) / 255
    step = x * (len(lut) - 1)
    if settings.style == "poster":
        step = np.round(step * 2) / 2
    k = np.minimum(step.astype(int), len(lut) - 2)
    tint = lut[k] + (lut[k + 1] - lut[k]) * (step - k.astype(np.float32))[..., None]
    amount = (
        1
        if settings.palette
        else {"steppe": 0.36, "gold": 0.78, "ink": 1, "night": 0.89, "poster": 0.94}[
            settings.style
        ]
    )
    mixed = (1 - amount) * (x[..., None] + (c - l[..., None]) * 1.25) + amount * tint
    lum = cv2.cvtColor(mixed, cv2.COLOR_BGR2GRAY)[..., None]
    return np.clip(lum + (mixed - lum) * settings.saturation, 0, 1)


@dataclass
class Place:
    """Where and when a frame is painted, so that patterns and strokes follow the hero."""

    phase: int = 0
    center: tuple = (0, 0)
    size: float = 0
    seeds: list | None = None
    drift: np.ndarray | None = None


def inks(settings):
    """The darkest colour of the palette for lines, the most vivid one for ornament."""
    colors = settings.palette or PRESETS[settings.style]["palette"]
    bgr = [tuple(v / 255 for v in bytes.fromhex(c[1:])[::-1]) for c in colors]
    return min(bgr, key=sum), max(bgr, key=lambda c: max(c) - min(c))


def paint(image, mask, settings, bounds, place=None):
    place = place or Place()
    out = np.zeros((*mask.shape, 4), np.uint8)
    x, y, w, h = cv2.boundingRect(mask)
    if not w:
        return out
    r = settings.dab
    p = 2 * r + 5
    scale = max(mask.shape) / 960
    reach = 3 * scale + 0.25 * r
    if settings.boil:
        p += ceil(reach)
    top, left = max(0, y - p), max(0, x - p)
    region = np.s_[top : y + h + p, left : x + w + p]
    image, mask = image[region], mask[region]
    strokes = None
    if settings.brush == "strokes":
        seeds = place.seeds or brushes.seed_grid(out.shape[:2], r)
        local = [(points - np.float32([left, top]), ids) for points, ids in seeds]
        color = fill(image.astype(np.float32) / 255, mask.astype(np.float32) / 255)
        strokes = brushes.strokes(color, r, local)
    drift = None
    if settings.ornament and place.drift is not None:
        drift = cv2.resize(np.float32(place.drift), out.shape[1::-1])[region]
    # Overlapping tiles bound the working set for high-resolution jobs.
    tile = 896
    halo = max(64 + p, 10 * r if settings.brush == "watercolor" else 0)
    painted = out[region]
    rows, cols = mask.shape
    for ty in range(0, rows, tile):
        for tx in range(0, cols, tile):
            y0, x0 = max(0, ty - halo), max(0, tx - halo)
            window = np.s_[y0 : ty + tile + halo, x0 : tx + tile + halo]
            local = _tile(
                image[window],
                mask[window],
                settings,
                bounds,
                strokes and [a[window] for a in strokes],
                (left + x0 - int(place.center[0]), top + y0 - int(place.center[1])),
                scale,
                # The horns must fit a small hero as well as a close-up.
                min(3, max(0.3, place.size / 300)) if place.size else scale,
                place.phase,
                None if drift is None else drift[window],
            )
            painted[ty : ty + tile, tx : tx + tile] = local[
                ty - y0 : ty - y0 + tile, tx - x0 : tx - x0 + tile
            ]
    if settings.boil:
        painted[:] = surface.boil(painted.copy(), settings.boil, reach, place.phase)
    return out


def _tile(image, mask, settings, bounds, strokes, offset, scale, motif, phase, drift):
    out = np.zeros((*mask.shape, 4), np.uint8)
    r = settings.dab
    alpha = mask.astype(np.float32) / 255
    color = fill(image.astype(np.float32) / 255, alpha)
    height = None
    if strokes:
        z, height = np.dstack([strokes[0], alpha]), strokes[1]
    elif settings.brush == "classic":
        z = kuwahara(kuwahara(np.dstack([color, alpha]), r), max(1, r - 2))
    else:
        wide = r if settings.brush == "flow" else min(32, round(1.6 * r))
        z = brushes.flow(np.dstack([color, alpha]), wide)
    # Keep the still's own colours, with slightly softer contrast.
    picture = (
        z[:, :, :3] * 0.88 + 0.08
        if bounds is None
        else grade(z[:, :, :3], settings, bounds)
    )
    line, accent = inks(settings)
    if settings.ornament:
        picture = surface.ornament(
            picture, settings.ornament, offset, motif, accent, drift
        )
    if settings.brush == "watercolor":
        picture = brushes.watercolor(picture, alpha, r, offset, 0)
    if settings.outline:
        picture = surface.outline(picture, color, alpha, settings.outline, r, line)
    if settings.texture != "none":
        picture = surface.texture(
            picture,
            settings.texture,
            settings.texture_amount,
            offset,
            scale,
            phase,
            height,
        )
    out[:, :, :3] = np.uint8(picture * 255 + 0.5)
    # Limit silhouette erosion on toes, horns and feathers.
    a = cv2.GaussianBlur(0.8 * alpha + 0.2 * z[:, :, 3], (5, 5), 0.72)
    out[:, :, 3] = np.uint8(
        np.clip((a - 0.5) * (1.0 + 0.7 * settings.edge) + 0.5, 0, 1) * 255 + 0.5
    )
    return out
