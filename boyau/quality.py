import cv2
import numpy as np

from .masks import components, touches


def compare(mask, prev):
    """Translation-compensated silhouette and relative area change."""
    a = (mask > 120).astype(np.uint8)
    b = (prev > 120).astype(np.uint8)
    ma, mb = cv2.moments(a), cv2.moments(b)
    if not min(ma["m00"], mb["m00"]):
        return (1.0, 1.0)
    dx, dy = [round(ma[k] / ma["m00"] - mb[k] / mb["m00"]) for k in ("m10", "m01")]
    aligned = cv2.warpAffine(
        b, np.float32([[1, 0, dx], [0, 1, dy]]), a.shape[::-1], flags=cv2.INTER_NEAREST
    )
    return (
        1 - min(ma["m00"], mb["m00"]) / max(ma["m00"], mb["m00"]),
        1 - cv2.countNonZero(a & aligned) / max(1, cv2.countNonZero(a | aligned)),
    )


def assess(mask, neighbors, box=None):
    _labels, stats, _, ids = components(mask, 120)
    if not ids:
        return ["empty"], 0.0
    area = stats[ids[0], 4]
    reasons = []
    penalty = 0.0
    if box and touches(mask, box):
        reasons.append("crop_edge")
        penalty += 0.45
    if np.any(mask[[0, -1], :] > 120) or np.any(mask[:, [0, -1]] > 120):
        reasons.append("cut_by_frame")
        penalty += 0.2
    scraps = stats[ids[1:], 4].sum() / area
    if scraps > 0.025 or len(ids) > 6:
        reasons.append("scraps")
    bg = (mask <= 120).astype(np.uint8)
    padded = cv2.copyMakeBorder(bg, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
    cv2.floodFill(padded, None, (0, 0), 0)
    holes = cv2.countNonZero(padded) / area
    if holes > 0.12:
        reasons.append("holes")
    delta, jump = min(
        (compare(mask, n) for n in neighbors if n.max() > 120),
        default=(0.0, 0.0),
        key=sum,
    )
    if delta > 0.24:
        reasons.append("area_jump")
    if jump > 0.54:
        reasons.append("contour_jump")
    penalty += min(0.3, holes * 0.45) + min(0.4, scraps) + delta * 0.5 + jump * 0.45
    return reasons, round(max(0.0, float(1 - penalty)), 4)


def soften(mask, neighbors):
    # Suppress only small matte fluctuations at already uncertain pixels.
    if len(neighbors) != 2:
        return mask
    a, b = neighbors
    same = (
        (cv2.absdiff(mask, a) < 36)
        & (cv2.absdiff(mask, b) < 36)
        & (mask > 5)
        & (mask < 250)
    )
    avg = cv2.addWeighted(a, 0.5, b, 0.5, 0)
    return np.where(same, cv2.addWeighted(mask, 0.7, avg, 0.3, 0), mask)


def refine(image, mask):
    # Guided filter aligns a low-resolution matte with local luminance edges.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    p = mask.astype(np.float32)

    def mean(x):
        return cv2.blur(x, (7, 7))

    g, m = mean(gray), mean(p)
    a = (mean(gray * p) - g * m) / (mean(gray * gray) - g * g + 45)
    q = mean(a) * gray + mean(m - a * g)
    return np.uint8(np.clip((q - 30) * 255 / 195, 0, 255))
