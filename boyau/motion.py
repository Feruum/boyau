"""Recover missing extremities from camera-compensated frame differences."""

import cv2
import numpy as np

from .masks import clean


def dilate(mask, r):
    return cv2.dilate(mask, np.ones((2 * r + 1,) * 2, np.uint8))


def evidence(image, foreground, refs):
    """Only count changes against visible background in several reference frames."""
    size = image.shape[1::-1]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    background = (dilate(foreground, 12) < 20).astype(np.uint8)
    pts = cv2.goodFeaturesToTrack(gray, 400, 0.005, 10, mask=background)
    if pts is None or len(pts) < 16:
        return None
    soft = cv2.GaussianBlur(image, (7, 7), 2)
    warm = image[:, :, 2].astype(np.int16) - image[:, :, 0] > 4
    differences = []
    absolute = []
    for other, occupied in refs:
        ref = cv2.cvtColor(other, cv2.COLOR_BGR2GRAY)
        q, ok, err = cv2.calcOpticalFlowPyrLK(gray, ref, pts, None)
        valid = (ok.ravel() > 0) & (err.ravel() < 12)
        if valid.sum() < 12:
            continue
        transform, inliers = cv2.estimateAffinePartial2D(q[valid], pts[valid])
        if transform is None or inliers.mean() < 0.62:
            continue
        aligned = cv2.warpAffine(
            other, transform, size, borderMode=cv2.BORDER_REPLICATE
        )
        absolute.append(cv2.absdiff(aligned, image).max(2))
        blurred = cv2.GaussianBlur(aligned, (7, 7), 2)
        # Dark clothing against a brighter floor, or exposed skin.
        delta = cv2.subtract(blurred, soft).max(2)
        delta[warm] = cv2.absdiff(blurred, soft).max(2)[warm]
        delta[cv2.warpAffine(occupied, transform, size) > 100] = 0
        differences.append(delta)
    if len(differences) < 3:
        return None
    d = np.partition(differences, 1, axis=0)[1]
    if (d > 24).mean() > 0.26:
        return None
    # Preserve absolute change separately for a foot against a shadow.
    absolute = np.partition(absolute, 1, axis=0)[1]
    return cv2.merge(
        [
            np.uint8(np.clip((d.astype(np.float32) - 9) * 17, 0, 255)),
            absolute,
            np.zeros_like(d),
        ]
    )


def recover_leg(mask, neighbors, gray, change):
    """Extend a short silhouette only along a connected, moving lower limb."""
    _, y, _, height = cv2.boundingRect((mask > 100).astype(np.uint8))
    pred = cv2.max(*neighbors)
    _, py, _, ph = cv2.boundingRect((pred > 90).astype(np.uint8))
    if py + ph < y + height * 1.16:
        return mask
    r = max(1, round(max(gray.shape) / 64))
    add = np.uint8(np.clip((change.astype(np.float32) - 10) * 18, 0, 255))
    add[: y + round(0.67 * height)] = 0
    add[(dilate(pred, 2 * r) < 60) | (gray > 95)] = 0
    add = cv2.morphologyEx(add, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    add = cv2.morphologyEx(
        add,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r + 1, 3 * r + 1)),
    )
    _, labels, stats, _ = cv2.connectedComponentsWithStats((add > 75).astype(np.uint8))
    reaches = (
        (stats[:, 1] + stats[:, 3] > y + height * 1.12)
        & (stats[:, 1] < y + height + 4)
        & (stats[:, 3] > stats[:, 2])
    )
    reaches[0] = False
    extension = add * reaches[labels].astype(np.uint8)
    return cv2.max(mask, extension)


def restore(image, mask, seed, neighbors, other, motion):
    if motion is None:
        return mask
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dark = cv2.mean(gray, mask=(seed > 120).astype(np.uint8))[0] < 60
    warm = image[:, :, 2].astype(np.int16) - image[:, :, 0] > 8
    pred = cv2.max(seed, cv2.max(*neighbors))
    support = (dilate(pred, 24) > 55) & (other < 60)
    moving = motion[:, :, 0] * (support & ((gray < 56) | warm)).astype(np.uint8)
    moving = cv2.morphologyEx(moving, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    out = cv2.max(mask, cv2.min(seed, dilate(moving, 4)))
    out = cv2.max(out, moving)
    if dark:
        stable = cv2.min(*neighbors)
        out = cv2.max(out, stable * (gray < 36).astype(np.uint8))
        bridge = cv2.morphologyEx(
            out, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (47, 47))
        )
        out = cv2.max(
            out, bridge * ((dilate(pred, 15) > 45) & (gray < 32)).astype(np.uint8)
        )
        out = cv2.max(
            out, cv2.min(dilate(moving, 10), pred) * (gray < 25).astype(np.uint8)
        )
        out = recover_leg(out, neighbors, gray, motion[:, :, 1])
    out[other > 60] = 0
    out = clean(cv2.morphologyEx(out, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), 0.04)
    if not 0.85 < cv2.countNonZero(out) / max(1, cv2.countNonZero(mask)) < 1.8:
        return mask
    return out
