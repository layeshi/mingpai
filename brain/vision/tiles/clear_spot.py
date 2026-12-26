"""Test whether a new public face lies in an earlier empty patch of the table."""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
from river_map import view


@dataclass
class Plane:
    frame: int
    ms: float
    points: dict
    centres: np.ndarray
    height: float


def plane(row):
    w, h = row["size"]
    xy = np.float32([t["quad"] for t in row["tiles"]]).reshape(-1, 4, 2).mean(
        axis=1
    ) * (640 / w)
    return Plane(row["frame"], row["t_ms"], view(row).cells, xy, h * 640 / w)


def vacant(previous, current, i):
    """Project centre and local scale. Require nearby anchors and a margin on all sides."""
    p, q = previous.points, current.points
    keys = sorted(j for j in p.keys() & q.keys() if j != i and p[j][:2] == q[j][:2])
    if len(keys) < 7 or i not in q or i in p:
        return None
    start, end = [np.float64([d[k][2] for k in keys]) for d in (p, q)]
    h, mask = cv2.findHomography(end, start, cv2.RANSAC, 2.5)
    if h is None:
        return None
    good = mask.ravel().astype(bool)
    if good.sum() < max(7, 0.8 * len(keys)):
        return None
    _, _, pos, size = q[i]
    hull = cv2.convexHull(np.float32(end[good]))
    if (
        cv2.contourArea(hull) < 14 * size**2
        or cv2.pointPolygonTest(hull, tuple(map(float, pos)), True) < -2.5 * size
    ):
        return None
    sample = np.float64([[pos, pos + [size, 0], pos + [0, size]]])
    a, b, c = cv2.perspectiveTransform(sample, h)[0]
    scale = float(np.sqrt(np.linalg.norm(b - a) * np.linalg.norm(c - a)))
    if (
        not 0.45 * size <= scale <= 2.3 * size
        or min(*a, 640 - a[0], previous.height - a[1]) < 1.25 * scale
    ):
        return None
    dist = float(np.linalg.norm(previous.centres - a, axis=1).min() / scale)
    if not dist >= 1.25:
        return None
    return {
        "frame": previous.frame,
        "anchors": int(good.sum()),
        "clearance": round(dist, 4),
    }


class ClearSpot:
    def __init__(self):
        self.history = deque(maxlen=36)

    def record(self, row):
        while self.history and row["t_ms"] - self.history[0].ms > 2200:
            self.history.popleft()
        self.history.append(plane(row))

    def check(self, row, i):
        end = plane(row)
        if not self.history:
            return None
        first = self.history[-1]
        results = []
        for ref in reversed(self.history):
            age = first.ms - ref.ms
            if not 250 <= age <= 1800:
                continue
            if results and results[-1]["ms"] - ref.ms < 120:
                continue
            early = vacant(ref, first, i)
            if not early:
                continue
            late = vacant(ref, end, i)
            if not late:
                continue
            results.append({"ms": ref.ms, "first": early, "second": late})
            if len(results) == 3 and results[0]["ms"] - ref.ms >= 300:
                return results
            results = results[-2:]
        return None
