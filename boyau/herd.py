"""A staggered group, anchored to the same ground throughout the cycle."""

import math
from functools import lru_cache

# Lateral position in silhouette widths, relative size. Add runners in gaps,
# keeping the nearest one at the centre and breaking up the skyline.
PLACES = (
    (0, 1),
    (-0.81, 0.83),
    (0.77, 0.74),
    (-0.54, 0.51),
    (0.23, 0.59),
    (-1.32, 0.65),
    (1.38, 0.92),
    (-1.13, 0.46),
    (0.91, 0.54),
    (-1.85, 0.88),
    (1.91, 0.63),
    (-1.58, 0.48),
)


def bounds(count, spread, size, width, height):
    step = width * (0.64 + 0.72 * spread)
    places = PLACES[:count]
    lo = min(x * step - s * width / 2 for x, s in places)
    hi = max(x * step + s * width / 2 for x, s in places)
    w = max(size[0], (hi - lo) * 1.08)
    h = max(size[1], height * 1.38, w / 2.32)
    return w, h, step, (w - hi - lo) / 2


def layout(cfg, sprites, size, length):
    boxes = [(*s["offset"], *s["rect"][2:]) for s in sprites]
    if not boxes:
        boxes.append((0, 0, *size))
    left = min(x for x, y, w, h in boxes)
    feet = max(y + h for x, y, w, h in boxes)
    width = max(x + w for x, y, w, h in boxes) - left
    height = feet - min(y for x, y, w, h in boxes)
    places = PLACES[: cfg.herd]
    w, h, step, centre = bounds(cfg.herd, cfg.herd_spread, size, width, height)
    zoom = min(1, 4088 / max(w, h))
    canvas = tuple(2 * math.ceil(v * zoom / 2) + 8 for v in (w, h))
    drawings = math.ceil(length / cfg.hold)
    # Golden-angle steps, resolving collisions on short cycles.
    phases = []
    for i in range(cfg.herd):
        phase = int((i * 0.618034 % 1) * drawings)
        while i < drawings and phase in phases:
            phase = (phase + 1) % drawings
        phases.append(phase)
    copies = []
    for i, (x, s) in sorted(enumerate(places), key=lambda p: p[1][1]):
        cx = centre + x * step
        ground = h * (0.92 - 0.47 * (1 - s))
        phase = 0 if cfg.mode == "range" else phases[i] * cfg.hold
        copies.append(
            {
                "offset": [
                    round(4 + zoom * (cx - (left + width / 2) * s)),
                    round(4 + zoom * (ground - feet * s)),
                ],
                "scale": zoom * s,
                "phase": phase,
                "order": len(copies),
                "fade": round(0.36 * (1 - s), 3),
            }
        )
    return canvas, copies


def layers(root, subjects, sequence, size, copies, hold):
    from PIL import Image

    from .storage import file

    px = max(abs(x) for _, x, _ in sequence)
    py = max(abs(y) for _, _, y in sequence)

    @lru_cache(maxsize=min(24, 24_000_000 // math.prod(size)))
    def drawing(i):
        unit = Image.new("RGBA", size)
        for sid in subjects:
            with Image.open(file(root, "painted", i, sid)) as src:
                unit.alpha_composite(src)
        box = unit.getbbox()
        if box:
            return unit.crop(box), box[:2]

    period = math.ceil(len(sequence) / hold) * hold

    def frame(j):
        for copy in copies:
            i, x, y = sequence[(j - j % hold + copy["phase"]) % period]
            item = drawing(i)
            if not item:
                continue
            sprite, (u, v) = item
            scale = copy["scale"]
            pos = tuple(
                a + round(b * scale)
                for a, b in zip(copy["offset"], (u + x + px, v + y + py))
            )
            if scale != 1:
                dims = tuple(max(1, round(d * scale)) for d in sprite.size)
                sprite = sprite.resize(dims, Image.Resampling.LANCZOS)
            fade = copy["fade"]
            if fade:
                lut = [round(c + (255 - c) * fade) for c in range(256)]
                sprite = sprite.point(lut * 3 + list(range(256)))
            yield sprite, pos

    return frame


def framing(meta, size):
    """All poses of every copy occur once per cycle, regardless of phase."""
    boxes = []
    for copy in meta.get("copies", [{"offset": (0, 0), "scale": 1}]):
        u, v = copy["offset"]
        s = copy["scale"]
        for sprite in meta["sprites"]:
            x, y = sprite["offset"]
            w, h = sprite["rect"][2:]
            x, y = u + round(x * s), v + round(y * s)
            boxes.append((x, y, x + max(1, round(w * s)), y + max(1, round(h * s))))
    if not boxes:
        boxes.append((0, 0, meta["width"], meta["height"]))
    left, top, right, bottom = (
        fn(values) for fn, values in zip((min, min, max, max), zip(*boxes))
    )
    # Different subjects may share one rounded sprite in the composite.
    box = left - 2, top - 2, right + 2, bottom + 2
    w, h = size
    portrait = w < h
    ground = 0.78 if portrait else 0.86
    scale = min(
        2,
        w * (0.82 if portrait else 0.91) / (right - left + 4),
        h * (ground - 0.06) / (bottom - top + 4),
    )
    dims = tuple(max(1, round(d * scale)) for d in (right - left + 4, bottom - top + 4))
    pos = (
        round(w * (0.46 if portrait else 0.5) - dims[0] / 2),
        round(h * ground) - dims[1],
    )
    return box, dims, pos, scale
