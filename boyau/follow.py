"""Turn a tracked hero into mattes.

The tracker decides what belongs to the hero, BiRefNet only sharpens the edge in
a narrow band, and neighbouring frames (moved by optical flow) repair what is
left. All sizes scale with the hero, nothing is tuned to a particular clip.
"""

import cv2
import numpy as np

from .masks import components


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def area(mask):
    return cv2.countNonZero((mask > 127).astype(np.uint8))


def overlap(a, b):
    a, b = a > 127, b > 127
    return float((a & b).sum() / max(1, (a | b).sum()))


def center(mask):
    m = cv2.moments((mask > 127).astype(np.uint8), True)
    return np.array([m["m10"], m["m01"]]) / max(1, m["m00"])


def steady(mask, prev):
    """Overlap after removing the translation between two frames."""
    d = center(mask) - center(prev)
    moved = cv2.warpAffine(
        prev, np.float32([[1, 0, d[0]], [0, 1, d[1]]]), prev.shape[::-1]
    )
    return overlap(mask, moved)


def reliability(n, base, draft, others):
    """How far each frame's still mask can be trusted as a prompt, 0..1."""
    areas = [0] * n
    scores = [0.0] * n
    prev = current = None
    following = base(0)
    for i in range(n):
        prev, current = current, following
        following = base(i + 1) if i + 1 < n else None
        areas[i] = area(current)
        if not areas[i]:
            continue
        near = [steady(current, m) for m in (prev, following) if m is not None]
        score = overlap(current, draft(i)) * (np.mean(near) if near else 1.0)
        if np.any(current[[0, -1], :] > 127) or np.any(current[:, [0, -1]] > 127):
            score *= 0.6
        other = others(i)
        if other is not None and area(cv2.min(cv2.dilate(current, disk(8)), other)):
            score *= 0.6
        scores[i] = float(score)
    typical = np.median([a for a in areas if a] or [1])
    return [
        s * min(a, typical) / max(a, typical, 1)
        for s, a in zip(scores, areas, strict=True)
    ]


def seeds(scores):
    """The best frame of each stretch of the clip. Several conditioning frames
    keep a limb that is blurred in one of them."""
    n = len(scores)
    count = max(1, min(4, round(n / 18)))
    edges = [round(n * k / count) for k in range(count + 1)]
    best = [
        max(range(a, b), key=scores.__getitem__)
        for a, b in zip(edges, edges[1:], strict=False)
    ]
    top = max(scores)
    return [i for i in best if scores[i] > max(0.4, 0.6 * top)] or [
        max(range(n), key=scores.__getitem__)
    ]


def interior_points(mask, count, label):
    core = (mask > 127).astype(np.uint8)
    size = np.sqrt(cv2.countNonZero(core))
    if not size:
        return []
    depth = cv2.distanceTransform(
        cv2.copyMakeBorder(core, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5
    )[1:-1, 1:-1]
    points = []
    for _ in range(count):
        _, best, _, (x, y) = cv2.minMaxLoc(depth)
        if best < 2:
            break
        points.append([int(x), int(y), label])
        cv2.circle(depth, (x, y), max(8, round(size / 4)), 0, -1)
    return points


def prompt(i, mask, other):
    """A box and interior points: cleaner than feeding a mask that may hold
    background between the legs."""
    labels, _, _, ids = components(mask, 127)
    main = np.uint8(labels == ids[0]) * 255
    x, y, w, h = cv2.boundingRect(main)
    points = interior_points(main, 5, 1)
    if other is not None:
        points += interior_points(cv2.subtract(other, cv2.dilate(main, disk(5))), 2, 0)
    return {"frame": i, "box": [x, y, x + w, y + h], "points": points}


def crops(shape, masks_boxes, clicks, trusted=()):
    """A constant window that follows the hero; the whole frame for large heroes."""
    height, width = shape
    n = len(masks_boxes)
    full = [[0, 0, width, height]] * n
    good = [i for i, b in enumerate(masks_boxes) if b[2]]
    if not good:
        return full
    span = max(
        np.percentile([masks_boxes[i][2] for i in good], 98) / width,
        np.percentile([masks_boxes[i][3] for i in good], 98) / height,
    )
    fraction = float(min(1, max(0.35, span * 1.7)))
    if fraction > 0.75:
        return full
    w, h = int(width * fraction) // 2 * 2, int(height * fraction) // 2 * 2
    out = []
    cx, cy = [
        np.interp(
            range(n),
            good,
            [masks_boxes[i][a] + masks_boxes[i][a + 2] / 2 for i in good],
        )
        for a in (0, 1)
    ]
    for i in range(n):
        x = int(np.clip(cx[i] - w / 2, 0, width - w))
        y = int(np.clip(cy[i] - h / 2, 0, height - h))
        out.append([x, y, x + w, y + h])
    # An unusual reach of a limb must not fall outside the window.
    margin = round(0.02 * max(width, height))
    for i in trusted:
        x, y, bw, bh = masks_boxes[i]
        x0, y0, x1, y1 = out[i]
        if (
            x < x0 + (margin if x0 else 0)
            or y < y0 + (margin if y0 else 0)
            or x + bw > x1 - (margin if x1 < width else 0)
            or y + bh > y1 - (margin if y1 < height else 0)
        ):
            return full
    # A click must be visible to the tracker.
    for i, px, py, _ in clicks:
        x0, y0, x1, y1 = out[i]
        if not (x0 <= px < x1 and y0 <= py < y1):
            return full
    return out


def clipped(prob, box):
    """The tracked hero runs into a window edge that is not the frame edge."""
    x0, y0, x1, y1 = box
    height, width = prob.shape
    roi = prob[y0:y1, x0:x1] > 127
    return bool(
        (x0 and roi[:, 0].any())
        or (y0 and roi[0].any())
        or (x1 < width and roi[:, -1].any())
        or (y1 < height and roi[-1].any())
    )


def doubtful(n, tracked, base, scores):
    """Frames where the tracker lost the hero and a trusted still mask can help."""
    areas = [area(tracked(i)) for i in range(n)]
    bad = []
    for i in range(n):
        near = [a for a in areas[max(0, i - 6) : i + 7] if a]
        collapsed = not near or areas[i] < 0.6 * np.median(near)
        disagrees = scores[i] > 0.6 and overlap(tracked(i), base(i)) < 0.55
        if collapsed or disagrees:
            bad.append(i)
    extra = []
    for i in bad:
        window = range(max(0, i - 2), min(n, i + 3))
        best = max(window, key=scores.__getitem__)
        if scores[best] > 0.45 and all(abs(best - e) > 4 for e in extra):
            extra.append(best)
    return extra[:4]


def fill_specks(core, largest):
    """Close pinholes in place; wider openings are real gaps."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(1 - core, connectivity=4)
    height, width = core.shape
    for j in range(1, count):
        x, y, w, h, a = stats[j]
        if a <= largest and x > 0 and y > 0 and x + w < width and y + h < height:
            core[labels == j] = 1


def clicked(prob_smooth, core, clicks, size):
    """A visitor's click settles what the tracker only half-sees around it."""
    reach = np.zeros_like(core)
    removed = np.zeros(core.shape, bool)
    for x, y, positive in clicks:
        reach[:] = 0
        cv2.circle(reach, (x, y), max(8, round(size / 5)), 1, -1)
        half = (prob_smooth > (0.35 if positive else 0)).astype(np.uint8) & reach
        if positive:
            _, parts = cv2.connectedComponents(half)
            if parts[y, x]:
                core[parts == parts[y, x]] = 1
        else:
            cv2.circle(reach, (x, y), max(8, round(size / 5)), 0, -1)
            cv2.circle(reach, (x, y), max(4, round(size / 20)), 1, -1)
            out = (reach > 0) & (prob_smooth < 0.8)
            core[out] = 0
            removed |= out
    return removed


def compose(prob, base, clicks=()):
    """Matte of one frame from the tracker probability and the BiRefNet candidate.

    clicks: [(x, y, positive)] the visitor placed on this frame.
    """
    p = cv2.GaussianBlur(prob.astype(np.float32) / 255, (0, 0), 1.6)
    core = (p > 0.5).astype(np.uint8)
    size = np.sqrt(cv2.countNonZero(core))
    if size < 3:
        return np.zeros_like(prob)
    # Opening removes dust, but would also erase a thin leg or tail that the
    # tracker is sure of, so sure pixels come back.
    strong = (prob > 204).astype(np.uint8)
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, disk(2)) | strong
    # A blurred limb is half-seen: close slits where the tracker still sees it.
    # A real gap between legs has no probability and stays open.
    closed = cv2.morphologyEx(core, cv2.MORPH_CLOSE, disk(max(3, round(size / 50))))
    core |= closed & (p > 0.2).astype(np.uint8)
    fill_specks(core, size * size * 0.002)
    removed = clicked(p, core, clicks, size)
    labels, stats, _, ids = components(core * 255, 127)
    if not ids:
        return np.zeros_like(prob)
    keep = stats[:, 4] >= max(12, 0.006 * stats[ids[0], 4])
    for j in ids[1:]:
        # A small piece stays only when nearly certain, like a paw behind a perch.
        if not keep[j] and stats[j, 4] >= 12 and prob[labels == j].mean() > 230:
            keep[j] = True
    # A loose piece must be something the tracker is sure of, like a tail tip
    # behind a leg, not a lump of the perch.
    for j in ids[1:]:
        if keep[j] and p[labels == j].mean() < 0.78:
            keep[j] = False
    for x, y, positive in clicks:
        if positive and labels[y, x]:
            keep[labels[y, x]] = True
    keep[0] = False
    core = keep[labels].astype(np.uint8)
    r = max(3, round(size / 80))
    inner = cv2.erode(core, disk(r))
    outer = cv2.dilate(core, disk(r))
    soft = np.clip((p - 0.5) * 4 + 0.5, 0, 1)
    b = base.astype(np.float32) / 255
    # Trust the fine edge only where it agrees with the tracker on a local window:
    # a paw that BiRefNet missed, or a log it kept, does not get to decide.
    window = (6 * r + 1,) * 2
    both = cv2.blur(np.minimum(b, core.astype(np.float32)), window)
    either = cv2.blur(np.maximum(b, core.astype(np.float32)), window)
    trust = np.clip((both / np.maximum(either, 1e-6) - 0.55) / 0.3, 0, 1)
    out = trust * b + (1 - trust) * soft
    # Inside, only a confident "background" from both may open a hole.
    hole = (b < 0.25) & (p < 0.85) & (trust > 0.5)
    out[(inner > 0) & ~hole] = 1
    sure = (strong > 0) & (core > 0)
    out[sure] = np.maximum(out[sure], prob[sure] / 255)
    # The band may sharpen the tracker's edge but not spill far past it: a rim of
    # background around a gap would show as a pale outline once painted.
    out = np.minimum(out, np.clip((p - 0.3) / 0.2, 0, 1))
    out[sure] = np.maximum(out[sure], prob[sure] / 255)
    out[(outer == 0) | removed] = 0
    out = np.uint8(out * 255 + 0.5)
    # Hairline slits between overlapping limbs read as scratches once painted.
    seen = (prob > 30) & ~removed
    closed = cv2.morphologyEx(out, cv2.MORPH_CLOSE, disk(max(3, round(size / 100))))
    return np.where(seen, np.maximum(out, closed), out)


class Motion:
    """Dense optical flow at a reduced size, used to move neighbours onto a frame."""

    def __init__(self, shape):
        self.scale = min(1, 640 / max(shape))
        self.maps = []
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def small(self, image):
        return cv2.resize(
            image, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA
        )

    def move(self, gray, other_gray, mask):
        """Return mask and picture of the other frame moved onto this one."""
        for target, source, x, y, picture in self.maps:
            if target is gray and source is other_gray:
                return cv2.remap(mask, x, y, cv2.INTER_LINEAR), picture
        flow = self.flow.calc(self.small(gray), self.small(other_gray), None)
        flow = cv2.resize(flow, gray.shape[::-1]) / self.scale
        yy, xx = np.indices(gray.shape, np.float32)
        x, y = xx + flow[:, :, 0], yy + flow[:, :, 1]
        picture = cv2.remap(other_gray, x, y, cv2.INTER_LINEAR)
        self.maps = [*self.maps[-1:], (gray, other_gray, x, y, picture)]
        return cv2.remap(mask, x, y, cv2.INTER_LINEAR), picture


def regions(mask, minimum, radius=2):
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, disk(radius))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    return [
        labels == j for j in range(1, len(stats)) if stats[j, cv2.CC_STAT_AREA] >= minimum
    ]


def silhouette_hull(mask):
    points = cv2.findNonZero(np.uint8(mask > 127))
    hull = np.zeros(mask.shape, np.uint8)
    if points is not None:
        cv2.fillConvexPoly(hull, cv2.convexHull(points), 1)
    return hull


def graft(mask, region, shape):
    """Add a neighbour's part, soft edges included: writing only the missing
    pixels would leave the old edge as a pale seam once painted."""
    near = cv2.dilate(region.astype(np.uint8), disk(5)) > 0
    out = mask.copy()
    # Two soft edges meeting add up to solid; a maximum would leave a hairline.
    out[near] = cv2.add(out, shape)[near]
    sealed = cv2.morphologyEx(out, cv2.MORPH_CLOSE, disk(7))
    out[near] = sealed[near]
    return out


def join(mask, prob, moved):
    """A detached paw whose leg the tracker only half-saw: fill the gap with what
    a neighbour shows there, so the limb is whole again."""
    solid = np.uint8(mask > 127)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(solid)
    if count < 3:
        return mask
    main = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    other = np.maximum(*moved)
    bridge = np.uint8((other > 127) & (prob > 25) & (solid == 0))
    bridge = cv2.morphologyEx(bridge, cv2.MORPH_OPEN, disk(2))
    near = cv2.dilate(np.uint8(labels == main), disk(3)) > 0
    _, parts = cv2.connectedComponents(bridge)
    out = mask
    for j in range(1, count):
        if j == main:
            continue
        loose = cv2.dilate(np.uint8(labels == j), disk(3)) > 0
        for k in np.intersect1d(parts[loose], parts[near]):
            if k:
                out = graft(out, parts == k, other)
    return out


def repair(motion, gray, mask, prob, base, neighbors):
    """Compare a matte region by region with both flow-warped neighbours.

    neighbors: [(gray, mask)] for the frames before and after.
    Returns the matte and reason codes: {code: fixed}.
    """
    if len(neighbors) != 2:
        return mask, {}
    moved = [motion.move(gray, g, m) for g, m in neighbors]
    total = max(1, area(mask), *(area(m) for m, _ in moved))
    minimum = max(30, 0.004 * total)
    r = max(4, round(np.sqrt(total) / 40))
    both = (moved[0][0] > 127) & (moved[1][0] > 127)
    around = [cv2.dilate(m, disk(r)) > 127 for m, _ in moved]
    out = mask.copy()
    reasons = {}

    def note(code, fixed):
        # One region left unresolved keeps the whole reason unresolved.
        reasons[code] = reasons.get(code, True) and fixed

    # The neighbours agree on a region that this frame lacks. Flow is inexact
    # along gaps, so only a whole limb (large) or a lost extremity (reaching out
    # of the silhouette) is taken back; slivers inside a gap stay open.
    hull = silhouette_hull(mask)
    for region in regions(both & (mask <= 127), minimum):
        size = int(region.sum())
        if size < 0.06 * total and hull[region].mean() > 0.5:
            continue
        evidence = max(
            float((prob[region] > 40).mean()), float((base[region] > 127).mean())
        )
        still = np.mean(
            [cv2.mean(cv2.absdiff(gray, g), region.astype(np.uint8))[0] for _, g in moved]
        )
        # Restore it when a model half-saw it, or when the picture there did not
        # change, so a fast limb that really left is not painted back.
        if evidence > 0.35 or (still < 9 and evidence > 0.05):
            out = graft(out, region, np.minimum(moved[0][0], moved[1][0]))
            note("part_lost", True)
        elif size > 4 * minimum:
            note("part_lost", False)
    # A whole limb that only one neighbour shows (the other has it hidden) comes
    # back when both models see it here and the picture matches that neighbour.
    usual = None
    for side, (shape, picture) in enumerate(moved):
        missing = (shape > 127) & (out <= 127)
        for region in regions(missing, 0.06 * total):
            if (prob[region] > 40).mean() < 0.6 or (base[region] > 127).mean() < 0.9:
                continue
            if usual is None:
                usual = cv2.mean(
                    cv2.absdiff(gray, neighbors[side][0]), np.uint8(mask <= 127)
                )[0]
            here = cv2.mean(cv2.absdiff(gray, picture), region.astype(np.uint8))[0]
            if here < 1.5 * max(usual, 4):
                out = graft(out, region, shape)
                # Only one witness: keep it, but let the visitor look.
                note("part_lost", False)
    bridged = join(out, prob, [m for m, _ in moved])
    if bridged is not out:
        # A guess across blur: keep it, but let the visitor check the frame.
        out = bridged
        note("part_lost", False)
    # This frame has a region that neither neighbour has anywhere near. A loose
    # piece goes unless the tracker is certain of it. An attached piece may be a
    # fast paw, so it goes only when both models doubt it.
    solid = np.uint8(mask > 127)
    _, labels = cv2.connectedComponents(solid)
    main = int(np.bincount(labels[solid > 0], minlength=2)[1:].argmax()) + 1
    for region in regions(solid & ~around[0] & ~around[1], minimum):
        loose = not (labels[region] == main).any()
        sure = float(prob[region].mean())
        if sure < (235 if loose else 140) and (loose or base[region].mean() < 128):
            # Take the soft rim too, or an outline of the piece stays behind.
            rim = cv2.dilate(region.astype(np.uint8), disk(5)) > 0
            out[rim & ~around[0] & ~around[1]] = 0
            note("background_between", True)
        elif region.sum() > 4 * minimum:
            note("background_between", False)
    return out, reasons
