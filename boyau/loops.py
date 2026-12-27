"""Loop endpoints are half-open. The frame at end is a reference, never duplicated."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Pose:
    mask: np.ndarray
    image: np.ndarray
    center: tuple
    area: int


def pose(image, alpha):
    binary = (alpha > 118).astype(np.uint8)
    m = cv2.moments(binary)
    area = int(m["m00"])
    cx, cy = [m[k] / max(1, area) for k in ("m10", "m01")]
    s = 42 / np.sqrt(max(1, area))
    transform = np.float32([[s, 0, 64 - cx * s], [0, s, 64 - cy * s]])
    mask = cv2.warpAffine(binary, transform, (128, 128), flags=cv2.INTER_NEAREST)
    color = cv2.warpAffine(image, transform, (128, 128))
    return Pose(mask, color, (cx, cy), area)


def similarity(a, b):
    if not a.area or not b.area:
        return 0.0
    overlap = a.mask & b.mask
    iou = cv2.countNonZero(overlap) / max(1, cv2.countNonZero(a.mask | b.mask))
    color = sum(cv2.mean(cv2.absdiff(a.image, b.image), mask=overlap)[:3]) / 3
    scale = min(a.area, b.area) / max(a.area, b.area)
    return iou * 0.68 + 0.2 * max(0, 1 - color / 95) + 0.12 * scale


def rank(poses, fps, cancel):
    n = len(poses)
    minimum = max(6, round(fps * 0.85))
    # Bound pair search even for long inputs. Reject holds and non-repeating motion.
    candidates = []
    for start in range(n - minimum):
        cancel()
        if not poses[start].area:
            continue
        moving = False
        for end in range(
            start + 1, min(n, start + max(minimum + 2, round(4 * fps)) + 1)
        ):
            if not poses[end].area:
                break
            score = similarity(poses[start], poses[end])
            if score < 0.84 and end - start > 1:
                moving = True
            if end - start < minimum or not moving or score < 0.83:
                continue
            other = []
            if start:
                other.append(similarity(poses[start - 1], poses[end - 1]))
            if end + 1 < n:
                other.append(similarity(poses[start + 1], poses[end + 1]))
            if not other:
                continue
            value = 0.58 * score + 0.42 * sum(other) / len(other)
            if value >= 0.84:
                candidates.append(
                    {"start": start, "end": end, "score": round(value, 5)}
                )
    chosen = []
    for item in sorted(candidates, key=lambda p: -p["score"]):
        if all(
            abs(c["start"] - item["start"]) + abs(c["end"] - item["end"]) > 4
            for c in chosen
        ):
            chosen.append(item)
            if len(chosen) == 8:
                break
    return chosen


def sequence(n, mode, loops, choice, centers, hold=1):
    if mode == "loop" and loops:
        s, e = loops[choice]["start"], loops[choice]["end"]
        dx, dy = np.subtract(centers[e], centers[s])
        order = [
            (
                i,
                round(dx * (0.5 - (i - s) / (e - s))),
                round(dy * (0.5 - (i - s) / (e - s))),
            )
            for i in range(s, e)
        ]
    else:
        order = [(i, 0, 0) for i in range(n)]
        if mode == "pingpong":
            order += order[-2:0:-1]
    # On twos or threes: a drawing stays for several frames, the length is unchanged.
    return [order[j - j % hold] for j in range(len(order))]
