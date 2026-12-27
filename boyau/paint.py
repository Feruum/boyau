"""Square Kuwahara strokes, with one tonal mapping per track."""

import cv2
import numpy as np

from .presets import PRESETS


def levels(hist):
    cdf = hist.cumsum()
    if not cdf[-1]:
        return [0, 255]
    lo, hi = np.searchsorted(cdf, cdf[-1] * np.array([0.02, 0.98]))
    return [int(min(lo, hi - 36).clip(0)), int(max(hi, lo + 36).clip(max=255))]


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
    lo, hi = bounds
    x = np.clip((l * 255 - lo) / max(1, hi - lo), 0, 1)
    x = np.clip((0.68 * x**0.81 + 0.32 * l - 0.5) * settings.contrast + 0.5, 0, 1)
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


def paint(image, mask, settings, bounds):
    out = np.zeros((*mask.shape, 4), np.uint8)
    x, y, w, h = cv2.boundingRect(mask)
    if not w:
        return out
    r = settings.dab
    p = 2 * r + 5
    region = np.s_[max(0, y - p) : y + h + p, max(0, x - p) : x + w + p]
    # Overlapping tiles bound the working set for high-resolution jobs.
    tile = 896
    halo = 64 + p
    rows, cols = mask[region].shape
    for top in range(0, rows, tile):
        for left in range(0, cols, tile):
            y0, x0 = max(0, top - halo), max(0, left - halo)
            window = np.s_[y0 : top + tile + halo, x0 : left + tile + halo]
            local = _tile(image[region][window], mask[region][window], settings, bounds)
            out[region][top : top + tile, left : left + tile] = local[
                top - y0 : top - y0 + tile, left - x0 : left - x0 + tile
            ]
    return out


def _tile(image, mask, settings, bounds):
    out = np.zeros((*mask.shape, 4), np.uint8)
    r = settings.dab
    alpha = mask.astype(np.float32) / 255
    color = fill(image.astype(np.float32) / 255, alpha)
    z = kuwahara(kuwahara(np.dstack([color, alpha]), r), max(1, r - 2))
    out[:, :, :3] = np.uint8(grade(z[:, :, :3], settings, bounds) * 255 + 0.5)
    # Limit silhouette erosion on toes, horns and feathers.
    a = cv2.GaussianBlur(0.8 * alpha + 0.2 * z[:, :, 3], (5, 5), 0.72)
    out[:, :, 3] = np.uint8(
        np.clip((a - 0.5) * (1.0 + 0.7 * settings.edge) + 0.5, 0, 1) * 255 + 0.5
    )
    return out
