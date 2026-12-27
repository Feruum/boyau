"""What a painted frame borrows from its neighbours: calm colour, moving strokes, a place."""

from functools import lru_cache
from threading import local

import cv2
import numpy as np

from .brushes import seed_grid


class Clip:
    """Lazy access to a job's frames. Everything here depends only on the frame number,
    so any frame can be painted alone, again, or after a restart, with the same result."""

    def __init__(self, n, image, mask, dab, guard=lambda: None):
        self.n, self.mask, self.dab, self.guard = n, mask, dab, guard
        self.own = local()
        self.image = lru_cache(16)(image)
        self.small = lru_cache(16)(self._small)
        self.flow = lru_cache(32)(self._flow)

    def _small(self, i):
        gray = cv2.cvtColor(self.image(i), cv2.COLOR_BGR2GRAY)
        s = min(1, 640 / max(gray.shape))
        return cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

    def _flow(self, i, j):
        """Displacement from frame i to frame j, in full-size pixels at reduced size."""
        a = self.small(i)
        full = max(self.image(i).shape[:2])
        # Frames are painted in several threads, the flow object serves one.
        if not hasattr(self.own, "dis"):
            preset = cv2.DISOPTICAL_FLOW_PRESET_MEDIUM
            self.own.dis = cv2.DISOpticalFlow_create(preset)
        return self.own.dis.calc(a, self.small(j), None) * (full / max(a.shape))

    def steady(self, i, amount):
        """Average along the motion. Where the frames disagree, the current one wins."""
        image = self.image(i)
        if not amount:
            return image
        h, w = image.shape[:2]
        here = image.astype(np.float32)
        calm = cv2.GaussianBlur(here, (0, 0), 1.2)
        total, weight = here.copy(), np.ones((h, w), np.float32)
        yy, xx = np.indices((h, w), np.float32)
        for step in (-1, 1, -2, 2):
            j = i + step
            if not 0 <= j < self.n:
                continue
            there, back = self.flow(i, j), self.flow(j, i)
            hidden = cv2.resize(disagree(there, back, max(h, w)), (w, h))
            flow = cv2.resize(there, (w, h))
            other = cv2.remap(
                self.image(j),
                xx + flow[:, :, 0],
                yy + flow[:, :, 1],
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            ).astype(np.float32)
            # Compared after a blur, so that noise is averaged but a ghost is not.
            gap = cv2.absdiff(cv2.GaussianBlur(other, (0, 0), 1.2), calm).max(2)
            k = amount / abs(step) * np.exp(-((gap / 14) ** 2)) * (1 - hidden)
            total += other * k[..., None]
            weight += k
        return np.uint8(total / weight[..., None] + 0.5)

    @lru_cache(16)  # noqa: B019 - a clip lives as long as one paint stage
    def centers(self, sid):
        """Smoothed hero position per frame, the anchor of paper and ornament,
        and the usual size of the hero, one for the clip."""
        found, last, areas = [], None, []
        for i in range(self.n):
            self.guard()
            m = cv2.moments(self.mask(i, sid), binaryImage=True)
            if m["m00"]:
                last = m["m10"] / m["m00"], m["m01"] / m["m00"]
                areas.append(m["m00"])
            found.append(last)
        first = next((c for c in found if c), (0, 0))
        track = np.float64([c or first for c in found])
        padded = np.pad(track, ((3, 3), (0, 0)), mode="edge")
        kernel = np.exp(-np.square(np.arange(-3, 4) / 1.7))
        smooth = [np.convolve(padded[:, k], kernel / kernel.sum(), "valid") for k in (0, 1)]
        size = float(np.median(areas)) ** 0.5 if areas else 0
        return np.round(np.transpose(smooth)).astype(int), size

    @lru_cache(16)  # noqa: B019
    def drifts(self, sid):
        """How far the cloth has slid from its rigid place, per frame, at a small size.
        It follows the limbs through the optical flow, and slowly returns to rest."""
        centers, size = self.centers(sid)
        fields = []
        for i in range(self.n):
            self.guard()
            full = max(self.image(i).shape[:2])
            shape = self.small(i).shape
            h, w = (max(2, v // 2) for v in shape)
            if not i:
                fields.append(np.zeros((h, w, 2), np.float16))
                continue
            back = cv2.resize(self.flow(i, i - 1), (w, h), interpolation=cv2.INTER_AREA)
            k = max(h, w) / full
            yy, xx = np.indices((h, w), np.float32)
            before = cv2.remap(
                np.float32(fields[-1]),
                xx + back[:, :, 0] * k,
                yy + back[:, :, 1] * k,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            slid = 0.93 * before + back + np.float32(centers[i] - centers[i - 1])
            # Only the hero counts: the background moves its own way.
            mask = cv2.resize(self.mask(i, sid), (w, h), interpolation=cv2.INTER_AREA)
            inner = np.float32(mask > 200)
            sigma = max(1.0, 0.1 * size * k)
            weight = cv2.GaussianBlur(inner, (0, 0), sigma) + 1e-4
            slid = cv2.GaussianBlur(slid * inner[..., None], (0, 0), sigma)
            fields.append(np.float16(slid / weight[..., None]))
        return fields

    @lru_cache(16)  # noqa: B019
    def seeds(self, sid):
        """Stroke origins per frame. They ride the optical flow and keep their ids."""
        grid = seed_grid(self.image(0).shape[:2], self.dab)
        fresh = 1 << 31
        layers, frames = None, []
        for i in range(self.n):
            self.guard()
            r = 3 * self.dab + 8
            near = cv2.blur(self.mask(i, sid), (2 * r + 1,) * 2) > 0
            flow = self.flow(i - 1, i) if i else None
            current = []
            for k, (points, ids) in enumerate(grid):
                spacing = max(1.0, (near.size / max(1, len(points))) ** 0.5)
                if layers:
                    old, names = layers[k]
                    if len(old):
                        old = old + sample(flow, old, near.shape)
                    keep = inside(near, old)
                    old, names = old[keep], names[keep]
                    # Crowded strokes thin out, the oldest stays; a gap gets a new one.
                    order = np.argsort(names, kind="stable")
                    old, names = old[order], names[order]
                    _, one = np.unique(cell(old, spacing / 2), return_index=True)
                    old, names = old[one], names[one]
                    new = points[inside(near, points)]
                    taken = np.zeros(near.shape, np.uint8)
                    if len(old):
                        x, y = np.int32(old).T
                        taken[y, x] = 1
                        d = int(spacing * 0.7)
                        taken = cv2.dilate(taken, np.ones((2 * d + 1,) * 2, np.uint8))
                    new = new[~inside(taken > 0, new)]
                    points = np.concatenate([old, new])
                    ids = np.concatenate([names, fresh + np.arange(len(new))])
                    fresh += len(new)
                else:
                    keep = inside(near, points)
                    points, ids = points[keep], ids[keep] + k * 10_000_000
                current.append((np.float32(points), np.int64(ids)))
            layers = current
            frames.append(current)
        return frames


def disagree(there, back, full):
    """1 where going there and back misses the start: the spot is hidden in one frame."""
    h, w = there.shape[:2]
    k = max(h, w) / full
    yy, xx = np.indices((h, w), np.float32)
    x, y = xx + there[:, :, 0] * k, yy + there[:, :, 1] * k
    returned = cv2.remap(back, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    miss = np.square(there + returned).sum(2)
    allowed = 0.01 * (np.square(there) + np.square(returned)).sum(2) + 0.5 / k**2
    gone = (x < 0) | (y < 0) | (x > w - 1) | (y > h - 1)
    return cv2.dilate(np.float32((miss > allowed) | gone), np.ones((3, 3)))


def sample(flow, points, shape):
    h, w = flow.shape[:2]
    x = np.clip(points[:, 0] * w / shape[1], 0, w - 1).astype(int)
    y = np.clip(points[:, 1] * h / shape[0], 0, h - 1).astype(int)
    return flow[y, x]


def inside(mask, points):
    h, w = mask.shape
    x, y = np.floor(points).astype(int).reshape(-1, 2).T
    ok = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    ok[ok] = mask[y[ok], x[ok]]
    return ok


def cell(points, spacing):
    x, y = np.floor(points / spacing).astype(np.int64).reshape(-1, 2).T
    return y * 100_000 + x
