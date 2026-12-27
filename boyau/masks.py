"""Connected-component association and frame-local mask refinement."""

from dataclasses import dataclass

import cv2
import numpy as np

COLORS = (
    "#ed8936",
    "#38bdf8",
    "#a78bfa",
    "#5ad9a1",
    "#f45882",
    "#facc15",
    "#6083ff",
    "#d886fc",
)


def components(mask, threshold=110):
    _, labels, stats, centers = cv2.connectedComponentsWithStats(
        (mask > threshold).astype(np.uint8)
    )
    ids = sorted(range(1, len(stats)), key=lambda j: -stats[j, 4])
    return labels, stats, centers, ids


def crop(mask, padding=0.22):
    h, w = mask.shape
    x, y, b, d = cv2.boundingRect((mask > 65).astype(np.uint8))
    if not b or np.isinf(padding):
        return (0, 0, w, h)
    p = max(8, round(max(b, d) * padding))
    return max(0, x - p), max(0, y - p), min(w, x + b + p), min(h, y + d + p)


def touches(mask, box):
    x, y, r, b = box
    h, w = mask.shape
    return any(
        flag and np.any(line > 95)
        for flag, line in [
            (x > 0, mask[y:b, x]),
            (y > 0, mask[y, x:r]),
            (r < w, mask[y:b, r - 1]),
            (b < h, mask[b - 1, x:r]),
        ]
    )


def clean(mask, minimum=0.009):
    labels, stats, _, ids = components(mask, 70)
    if not ids:
        return np.zeros_like(mask)
    keep = stats[:, 4] >= max(4, stats[ids[0], 4] * minimum)
    keep[0] = False
    return mask * cv2.dilate(keep[labels].astype(np.uint8), np.ones((5, 5), np.uint8))


def recut(model, image, seed, pad, others=None):
    box = crop(seed, pad)
    x, y, r, b = box
    out = np.zeros_like(seed)
    roi = image[y:b, x:r]
    # Wider retries lift deep shadows so a black sleeve or hat remains
    # distinguishable from the darker background. Keep the first pass neutral.
    if (
        pad >= 0.45
        and others is not None
        and cv2.mean(image, mask=(seed > 128).astype(np.uint8))[1] < 60
    ):
        roi = cv2.LUT(roi, np.uint8(255 * (np.arange(256) / 255) ** 0.72))
    out[y:b, x:r] = model(roi)
    if others is not None:
        out[(others > seed) & (others > 40)] = 0
    labels, stats, _, ids = components(out, 65)
    counts = np.bincount(labels[seed > 90], minlength=len(stats))
    if ids and seed.any():
        valid = counts > 0.08 * stats[:, 4]
        # A boot can be disconnected by motion blur and absent from the coarse seed.
        if others is not None:
            radius = max(3, round(0.035 * max(seed.shape)))
            near = cv2.dilate(
                (seed > 100).astype(np.uint8), np.ones((radius * 2 + 1,) * 2, np.uint8)
            )
            support = np.bincount(labels[near > 0], minlength=len(stats))
            valid |= (support > 0.55 * stats[:, 4]) & (
                stats[:, 4] < 0.12 * max(1, cv2.countNonZero(seed))
            )
        valid[0] = False
        out *= cv2.dilate(valid[labels].astype(np.uint8), np.ones((5, 5), np.uint8))
    return clean(out), box


def fuse(general, human):
    # Reject spurious person predictions on large, non-human foregrounds.
    g = general > 100
    h = human > 115
    if g.mean() > 0.13 or (g & h).sum() < 0.25 * min(g.sum(), h.sum()) or not h.any():
        return general
    # Restrict low-confidence spill around people while retaining separate objects.
    return cv2.max(general, human)


@dataclass
class Track:
    id: int
    center: np.ndarray
    velocity: np.ndarray
    color: np.ndarray
    area: float
    last: int
    bbox: tuple
    count: int = 0
    mass: float = 0

    def predict(self, i):
        return self.center + self.velocity * min(3, i - self.last)

    def update(self, i, image, mask):
        binary = (mask > 115).astype(np.uint8)
        m = cv2.moments(binary, True)
        if not m["m00"]:
            return
        center = np.array([m["m10"], m["m01"]]) / m["m00"]
        if self.count:
            self.velocity = 0.45 * self.velocity + 0.55 * (center - self.center) / (
                i - self.last
            )
        self.center = center
        self.last = i
        self.area = m["m00"]
        self.mass += self.area
        self.color = 0.75 * self.color + 0.25 * np.array(
            cv2.mean(image, mask=binary)[:3]
        )
        self.count += 1

    def summary(self, n):
        return {
            "id": self.id,
            "color": COLORS[(self.id - 1) % len(COLORS)],
            "bbox": self.bbox,
            "coverage": self.count / n,
        }


def associate(tracks, i, image, alpha):
    labels, stats, centers, ids = components(alpha, 95)
    if not ids:
        return {}
    h, w = alpha.shape
    minimum = max(12, 0.0018 * h * w, 0.085 * stats[ids[0], 4])
    large = [j for j in ids if stats[j, 4] >= minimum][:8]
    colors = {
        j: np.array(cv2.mean(image, mask=(labels == j).astype(np.uint8))[:3])
        for j in large
    }
    active = [t for t in tracks if i - t.last <= 6]
    options = []
    for t in active:
        for j in large:
            distance = np.linalg.norm(centers[j] - t.predict(i)) / max(w, h)
            cost = (
                distance
                + 0.001 * np.linalg.norm(colors[j] - t.color)
                + 0.04 * abs(np.log(stats[j, 4] / t.area))
            )
            if distance < 0.31 or len(active) == len(large) == 1:
                options.append((cost, t.id, j))
    owners = {j: [] for j in large}
    assigned = set()
    for _, sid, j in sorted(options):
        if sid not in assigned and not owners[j]:
            owners[j].append(tracks[sid - 1])
            assigned.add(sid)
    # When two figures touch, partition their union by predicted motion and appearance.
    for t in active:
        if t.id in assigned:
            continue
        for j in large:
            x, y, b, d, a = stats[j]
            u, v = t.predict(i)
            if (
                owners[j]
                and x <= u < x + b
                and y <= v < y + d
                and a > 1.2 * owners[j][0].area
            ):
                owners[j].append(t)
                break
    for j in sorted(large, key=lambda j: centers[j, 0]):
        if not owners[j] and len(tracks) < 32:
            t = Track(
                len(tracks) + 1,
                centers[j],
                np.zeros(2),
                colors[j],
                float(stats[j, 4]),
                i,
                stats[j, :4].tolist(),
            )
            tracks.append(t)
            owners[j].append(t)
    result = {}
    for j, people in owners.items():
        if not people:
            continue
        region = (labels == j).astype(np.uint8)
        # Nearby disconnected extremities belong to their closest component.
        for k in ids:
            if stats[k, 4] < minimum * 0.05:
                break
            if k in owners:
                continue
            if min(
                large, key=lambda l: np.linalg.norm(centers[l] - centers[k])
            ) == j and np.linalg.norm(centers[k] - centers[j]) < 0.65 * max(
                stats[j, 2:4]
            ):
                region[labels == k] = 1
        region = cv2.dilate(region, np.ones((5, 5), np.uint8))
        mask = alpha * region
        if len(people) > 1:
            yy, xx = np.nonzero(mask)
            rgb = image[yy, xx].astype(np.float32)
            costs = []
            for t in people:
                u, v = t.predict(i)
                costs.append(
                    ((xx - u) ** 2 + (yy - v) ** 2) / t.area
                    + np.sum((rgb - t.color) ** 2, axis=1) / 16000
                )
            winner = np.argmin(costs, axis=0)
        for a, t in enumerate(people):
            part = mask.copy()
            if len(people) > 1:
                part[yy[winner != a], xx[winner != a]] = 0
            t.update(i, image, part)
            result[t.id] = part
    return result
