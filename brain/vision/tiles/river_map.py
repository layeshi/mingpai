"""Cross-check a proposed discard against positions on the same table plane."""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
from action_memory import readable
from landings import centre


@dataclass
class View:
    frame: int
    ms: float
    cells: dict
    visible: set


def view(row):
    points = {}
    for t in row["tiles"]:
        if (
            t["zone"] != "river"
            or not readable(t)
            or t.get("inferred_link")
            or t.get("border")
            or t["zone_score"] < 0.76
            or t.get("old_id") is not None
        ):
            continue
        p, w = centre(t, row["size"][0])
        if w > 3:
            points[t["id"]] = (t["code"], t["seat"], p, w)
    return View(row["frame"], row["t_ms"], points, {t["id"] for t in row["tiles"]})


def project(start, old, end, new):
    """Only other stable, widely spaced river markers determine the mapping."""
    x, y = start.cells, end.cells
    common = sorted(
        i for i in x.keys() & y.keys() if i not in (old, new) and x[i][:2] == y[i][:2]
    )
    if len(common) < 6:
        return None
    a, b = [np.float64([d[i][2] for i in common]) for d in (x, y)]
    matrix, mask = cv2.findHomography(a, b, cv2.RANSAC, 2.5)
    if matrix is None:
        return None
    good = mask.ravel().astype(bool)
    if good.sum() < max(6, 0.75 * len(common)):
        return None
    for cloud, target in ((a[good], x[old]), (b[good], y[new])):
        hull = cv2.convexHull(np.float32(cloud))
        if (
            cv2.contourArea(hull) < 12 * target[3] ** 2
            or cv2.pointPolygonTest(hull, tuple(map(float, target[2])), True)
            < -2.5 * target[3]
        ):
            return None
    p = cv2.perspectiveTransform(np.float64([[x[old][2]]]), matrix)[0, 0]
    dist = float(np.linalg.norm(p - y[new][2]) / y[new][3])
    if not dist < 0.38:
        return None
    return {
        "markers": [i for i, ok in zip(common, good, strict=True) if ok],
        "distance": round(dist, 4),
    }


class RiverMap:
    def __init__(self):
        self.views = deque(maxlen=120)
        self.moved = set()

    def record(self, row):
        for t in row["tiles"]:
            if readable(t) and t["zone"] == "meld":
                self.moved.add(t["id"])
        while self.views and row["t_ms"] - self.views[0].ms > 8000:
            self.views.popleft()
        self.views.append(view(row))

    def reappeared(self, event):
        """The same former position must agree in two recent views."""
        i = event["id"]
        if len(self.views) < 4 or i in self.moved:
            return None
        end = self.views[-1]
        if i not in end.cells or end.cells[i][:2] != (event["code"], event["seat"]):
            return None
        support = next(
            (
                v
                for v in reversed(self.views)
                if 90 <= end.ms - v.ms <= 450
                and i in v.cells
                and v.cells[i][:2] == end.cells[i][:2]
            ),
            None,
        )
        if not support:
            return None
        candidates = {}
        for prior in reversed(self.views):
            if i in prior.visible or support.ms - prior.ms < 400:
                continue
            for j, cell in prior.cells.items():
                if (
                    cell[:2] != end.cells[i][:2]
                    or j in self.moved
                    or j in candidates
                    or j in support.visible
                    or j in end.visible
                ):
                    continue
                if not any(
                    k.frame < prior.frame
                    and 90 <= prior.ms - k.ms <= 650
                    and j in k.cells
                    and k.cells[j][:2] == cell[:2]
                    for k in self.views
                ):
                    continue
                a = project(prior, j, support, i)
                if a:
                    b = project(prior, j, end, i)
                    if b:
                        candidates[j] = {
                            "id": j,
                            "frame": prior.frame,
                            "ms": prior.ms,
                            "code": event["code"],
                            "seat": event["seat"],
                            "support_frame": support.frame,
                            "before": a,
                            "after": b,
                        }
        return next(iter(candidates.values())) if len(candidates) == 1 else None
