"""Local, causal image evidence for V22.5.

An origin is a *patch* in an earlier camera chart, never an entity in a
ledger. No chaining of poses across a pan. Only score_clip opens labels.
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import math
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
NEW = ROOT / "build/v21/new"
OLD = ROOT / "build/v184/new"
METHODS = ("faces", "background", "fusion")
WINDOWS = (3, 6, 12)


def project(H, xy):
    return cv2.perspectiveTransform(np.asarray(xy, np.float64)[None], H)[0]


def normalise(x):
    centre = x.mean(0)
    scale = 2**0.5 / max(np.linalg.norm(x - centre, axis=1).mean(), 1e-6)
    return (x - centre) * scale, np.array(
        [[scale, 0, -centre[0] * scale], [0, scale, -centre[1] * scale], [0, 0, 1.0]]
    )


def dlt(a, b):
    """Hartley normalisation on BOTH inlier clouds. Reject poor rank."""
    x, A = normalise(a)
    y, B = normalise(b)
    X = np.column_stack((x, np.ones(len(x))))
    z = np.zeros_like(X)
    m = np.vstack(
        (np.hstack((X, z, -y[:, 0:1] * X)), np.hstack((z, X, -y[:, 1:2] * X)))
    )
    _, s, v = np.linalg.svd(m, full_matrices=False)
    if s[-2] < s[0] / 120 or s[-1] > 0.55 * s[-2]:
        return None
    H = np.linalg.solve(B, v[-1].reshape(3, 3) @ A)
    return H / H[2, 2] if abs(H[2, 2]) > 1e-8 else None


@dataclass
class Registration:
    H: np.ndarray | None = None
    support: int = 0
    error: float = 1.0
    model: str = "invalid"
    hull: np.ndarray | None = None

    @property
    def registration_valid(self):
        return self.H is not None and self.error <= 0.20 and self.support >= 5

    def local(self, p, scale):
        if not self.registration_valid:
            return False
        if self.hull is None:
            return True
        # Permit only local extrapolation, especially with a shallow affine fit.
        return (
            cv2.pointPolygonTest(self.hull, tuple(map(float, p)), True) >= -2.25 * scale
        )


@dataclass
class Patch:
    id: int
    zone: str
    q: np.ndarray
    p: np.ndarray
    width: float
    size: float
    code: str | None
    seat: int | None
    votes: tuple
    color: np.ndarray
    direct: bool
    grounded: bool


@dataclass
class View:
    frame: int
    ms: float
    segment: int
    anchors: dict
    patches: dict
    masks: list
    felt: tuple | None
    corners: tuple
    flip: dict
    hub: tuple | None


def table_hub(image, patches):
    """Locate the circular inset *if* its rim and surrounding river are visible."""
    river = [t for t in patches.values() if t.zone == "river"]
    if len(river) < 3:
        return None
    pts = np.array([t.p for t in river])
    scale = np.median([t.size for t in river])
    hsv = cv2.cvtColor(image[::2, ::2], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 10, 10), (27, 255, 144))
    possible = []
    for c in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        area = cv2.contourArea(c) * 4
        if not 4 * scale**2 < area < 25 * scale**2:
            continue
        centre, (minor, major), angle = cv2.fitEllipse(c * 2)
        if not (
            3.2 * scale < major < 7.6 * scale
            and 0.34 < minor / major < 0.90
            and 0.51 * minor * major < area < 0.94 * minor * major
            and 48 < angle < 132
        ):
            continue
        dist = np.linalg.norm(pts - centre, axis=1) / scale
        if np.median(dist) < 4.9 and (dist < 4.6).sum() >= 2:
            possible.append((centre, minor, major, angle))
    return possible[0] if len(possible) == 1 else None


def felt_palette(image):
    """Estimate the dominant cloth hue and exposure independently per view."""
    hsv = cv2.cvtColor(image[::8, ::8], cv2.COLOR_BGR2HSV).reshape(-1, 3)
    h, s, v = hsv.T
    good = (h >= 48) & (h <= 100) & (s > 68) & (v > 42) & (v < 198)
    if good.sum() < max(25, len(h) // 25):
        return None
    mode = np.bincount(h[good]).argmax()
    h, s, v = hsv[good & (np.abs(h.astype(int) - mode) < 5)].T
    if len(h) < 25:
        return None
    return (int(mode), int(np.median(s)), int(np.median(v)))


def table_corners(image, felt, tiles):
    """Sparse felt/seam junctions, inside a cloth surround. No free room features.

    Exclude even unclassified boxes. Do not run optical flow on a plain or
    periodic patch. Descriptor ratio and reverse check are applied per pair.
    """
    if not felt:
        return None, None
    small = cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, s, v = felt
    cloth = cv2.inRange(hsv, (h - 8, s - 65, int(0.55 * v)), (h + 8, 255, int(1.4 * v)))
    mask = cv2.inRange(cv2.blur(cloth, (21, 21)), 211, 255)
    for t in tiles:
        x, y, w, b = cv2.boundingRect(np.float32(t["quad"]) * 0.5)
        cv2.rectangle(mask, (x - 4, y - 4), (x + w + 4, y + b + 4), 0, -1)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    pts = cv2.goodFeaturesToTrack(gray, 40, 0.05, 16, mask=mask, blockSize=5)
    if pts is None:
        return None, None
    k, d = cv2.ORB_create(edgeThreshold=16).compute(
        gray, [cv2.KeyPoint(float(x), float(y), 31) for x, y in pts[:, 0]]
    )
    if not k:
        return None, None
    return np.float32([p.pt for p in k]) * 2, d


def junctions(a, b):
    x, u = a.corners
    y, v = b.corners
    if u is None or v is None or min(len(u), len(v)) < 2:
        return []

    def matches(l, r):
        return {
            (p.queryIdx, p.trainIdx)
            for p, q in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(l, r, k=2)
            if p.distance < 46 and p.distance < 0.65 * q.distance
        }

    rev = matches(v, u)
    return [(x[i], y[j]) for i, j in sorted(matches(u, v)) if (j, i) in rev]


def observe(row, image):
    """Only detector geometry, visible surface and direct reads enter a view."""
    anchors, patches, masks = {}, {}, []
    flip = Counter()
    felt = felt_palette(image)
    for t in row["tiles"]:
        zone, surface = t.get("zone"), t.get("surface")
        if zone == "hand" and t.get("seat") in (1, 2, 3) and not t.get("border"):
            flip[t["seat"], surface] += 1
        if zone in ("hand", "moving") or t.get("state") == "moving":
            masks.append(cv2.boundingRect(np.float32(t["quad"])))
            continue
        wall = zone == "wall" and surface == "back"
        if not wall and (zone not in ("river", "meld") or surface != "face"):
            continue
        if (
            t.get("border")
            or t.get("state") not in ("clear", "small", "uncertain")
            or t.get("zone_score", 0) < 0.68
            or t.get("score", 0) < 0.50
            or t.get("status") in ("predicted", "lost", "deleted", "missing")
            or t.get("region_conflict")
            or t.get("event_uncertain")
            or t["id"] >= 4_000_000_000
            or t.get("old_id") is not None
            or any(f > row["frame"] for f in t.get("read_frames", ()))
        ):
            continue
        q = np.float32(t["quad"])
        if q.shape != (4, 2) or not cv2.isContourConvex(q):
            continue
        size = math.sqrt(cv2.contourArea(q))
        width = min(math.dist(q[0], q[1]), math.dist(q[1], q[2]))
        if size < 9 or width < 5 or size > 75:
            continue
        p = q.mean(0)
        x, y = map(round, p)
        if not (2 <= x < image.shape[1] - 2 and 2 <= y < image.shape[0] - 2):
            continue
        color = cv2.mean(image[y - 2 : y + 3, x - 2 : x + 3])[:3]
        if wall and (color[2] > min(color[:2]) + 12 or max(color) > 192):
            continue
        direct = not (t.get("inferred_link") or t.get("pending_landing"))
        code = t.get("code") if (t.get("confidence") or 0) >= 0.82 else None
        # A single very clear landing may be all that is visible before
        # pickup. An inferred link is not needed to see a face, but cannot
        # establish identity or become a fit correspondence.
        grounded = zone != "river" or (
            t["score"] >= 0.70
            and t["zone_score"] >= 0.80
            and (t.get("confidence") or 0) >= 0.95
            and t["state"] == "clear"
        )
        a = Patch(
            t["id"],
            zone,
            q,
            p,
            width,
            size,
            code,
            t.get("seat"),
            tuple(t.get("river_scores") or ()),
            np.array(color),
            direct,
            grounded,
        )
        if not wall and code:
            patches[a.id] = a
        if (
            direct
            and t.get("seen", 0) >= 2
            and (wall or code)
            and t["state"] != "uncertain"
            and t["score"] >= 0.65
        ):
            anchors[a.id] = a
    # A tumbling tile often has an excellent face score. Its axes do not
    # agree with nearby table edges. Reject such reads even as query origins.
    river = [t for t in patches.values() if t.zone == "river"]
    if len(river) >= 4:

        def slope(t):
            return min(
                (
                    (math.degrees(math.atan2(y, x)) + 90) % 180 - 90
                    for x, y in np.diff(t.q[:3], axis=0)
                ),
                key=abs,
            )

        angles = [slope(t) for t in river]
        direction = float(np.median(angles))
        for t, theta in zip(river, angles):
            if abs(theta - direction) > 20 and abs(direction) < 24:
                t.grounded = False
                anchors.pop(t.id, None)
    # No tracker status can clear a visible hand/flight overlap.
    for i, t in list(anchors.items()):
        if any(l <= t.p[0] <= l + w and u <= t.p[1] <= u + h for l, u, w, h in masks):
            del anchors[i]
            t.grounded = False
    return View(
        row["frame"],
        row["t_ms"],
        row.get("segment", 0),
        anchors,
        patches,
        masks,
        felt,
        table_corners(image, felt, row["tiles"]),
        flip,
        table_hub(image, patches),
    )


class TablePlaneTracker:
    """Map an old local table chart (in reference pixels) to the new image."""

    def fit(self, a, b, width):
        if len(a) < 5 or len(a) != len(b) or width < 4:
            return Registration()
        a, b = np.ascontiguousarray(a, np.float64), np.ascontiguousarray(b, np.float64)
        if (
            a.shape != (len(a), 2)
            or b.shape != a.shape
            or not np.isfinite([a, b]).all()
        ):
            return Registration()
        tol = min(4.0, 0.19 * width)
        # A homography needs redundant 2-D support. Never turn a degenerate
        # projective estimate into a translation carried over from last time.
        for model in ("dlt", "affine") if len(a) >= 7 else ("affine",):
            if model == "dlt":
                _, mask = cv2.findHomography(
                    a, b, cv2.RANSAC, tol, maxIters=450, confidence=0.995
                )
            else:
                _, mask = cv2.estimateAffine2D(
                    a, b, ransacReprojThreshold=tol, maxIters=350
                )
            if mask is None:
                continue
            good = mask.ravel().astype(bool)
            n = int(good.sum())
            if n < max(7 if model == "dlt" else 5, len(a) * 0.66):
                continue
            x, y = a[good], b[good]
            sv = np.linalg.svd(x - x.mean(0), compute_uv=False)
            if sv[1] < max(sv[0] * 0.045, 0.43 * width * math.sqrt(n)):
                continue
            if model == "dlt":
                H = dlt(x, y)
            else:
                X, A = normalise(x)
                Y, B = normalise(y)
                M = np.linalg.lstsq(np.column_stack((X, np.ones(n))), Y, rcond=None)[0]
                H = np.linalg.solve(B, np.vstack((M.T, [0, 0, 1])) @ A)
            if H is None or not np.isfinite(H).all():
                continue
            den = x @ H[2, :2] + H[2, 2]
            if den.min() <= 0.1 or den.max() > 2.25 * den.min():
                continue
            pred = project(H, x)
            J = (H[:2, :2] - np.outer(pred.mean(0), H[2, :2])) / den.mean()
            if (
                not 0.34 < np.linalg.det(J) < 2.9
                or np.linalg.cond(J) > 2.45
                or J[0, 0] < 0.35
                or np.linalg.norm((pred - x).mean(0)) > 760
            ):
                continue
            err = float(np.sqrt(np.mean(np.sum((pred - y) ** 2, axis=1))) / width)
            if err <= 0.13:
                return Registration(H, n, err, model, cv2.convexHull(np.float32(x)))
        return Registration()

    @staticmethod
    def common(a, b):
        if a.segment != b.segment or a.frame >= b.frame or a.ms >= b.ms:
            return []
        return [
            i
            for i in sorted(a.anchors.keys() & b.anchors.keys())
            if a.anchors[i].zone == b.anchors[i].zone
            and a.anchors[i].code == b.anchors[i].code
            and (
                a.anchors[i].zone != "wall"
                or math.dist(a.anchors[i].color, b.anchors[i].color) < 42
            )
        ]

    def register(self, a, b, mode="fusion", exclude=()):
        ids = [
            i
            for i in self.common(a, b)
            if i not in exclude
            and (
                mode == "fusion"
                or (mode == "background") == (a.anchors[i].zone == "wall")
            )
        ]
        if a.segment != b.segment or a.frame >= b.frame or a.ms >= b.ms:
            return Registration()
        points = [(a.anchors[i].p, b.anchors[i].p) for i in ids]
        if mode != "faces":
            points.extend(junctions(a, b))
        if len(points) < 5:
            return Registration()
        width = sorted(b.anchors[i].width for i in ids)[len(ids) // 2] if ids else 16
        return self.fit(*zip(*points), width)


class SlotOccupancyWitness:
    """Positive cloth test. No absence-of-detection counter, no action inference."""

    def check(self, image, origin, reg, view=None):
        p = origin.mean(0)
        size = math.sqrt(cv2.contourArea(np.float32(origin)))
        out = {"state": "unknown", "registration_valid": False}
        if not reg.local(p, size):
            return out
        q = project(reg.H, origin)
        scale = math.sqrt(cv2.contourArea(np.float32(q)))
        if not (
            max(8, 0.48 * size) < scale < min(85, 2.1 * size)
        ) or not cv2.isContourConvex(np.float32(q)):
            return out
        x, y = q.mean(0)
        h, w = image.shape[:2]
        out.update(
            registration_valid=True,
            xy=[round(float(x), 2), round(float(y), 2)],
            scale=round(scale, 2),
            model=reg.model,
            support=reg.support,
            fit_rms=round(reg.error, 4),
        )
        if x < 0 or y < 0 or x >= w or y >= h:
            return out
        if (
            q.min() < 1
            or q[:, 0].max() >= w - 1
            or q[:, 1].max() + 0.55 * scale >= h - 1
        ):
            return out | {"state": "occluded"}
        if view and any(
            l - 0.34 * scale < x < l + b + 0.34 * scale
            and u - 0.4 * scale < y < u + d + 0.35 * scale
            for l, u, b, d in view.masks
        ):
            return out | {"state": "occluded"}
        # Inspect top, contact plane and guard separately. In this oblique
        # view the top projects ABOVE the footprint. Sweep down through a
        # height band, never certify by sampling a single displaced pixel.
        r = round(scale * 0.60)
        X, Y = round(x), round(y)
        if X - r < 0 or Y - r < 0 or X + r >= w or Y + r >= h:
            return out | {"state": "occluded"}
        hsv = cv2.cvtColor(
            image[Y - r : Y + r + 1, X - r : X + r + 1], cv2.COLOR_BGR2HSV
        )
        H, S, V = cv2.split(hsv)
        if V.mean() < 31 or (V > 248).mean() > 0.50 or (S.max() < 20 and V.std() < 4):
            return out
        u = max(2, round(0.23 * scale))
        top = np.s_[r - u : r + u + 1, r - u : r + u + 1]
        bright = (V > 146) & (S < 94)
        blue = (H > 101) & (H < 125) & (S > 136) & (V > 55)
        # A sleeve can have the same hue as a back. Require support on
        # both sides of centre and a visible boundary to the surrounding felt.
        sides = blue[r - u : r + u + 1, [r - u, r + u]]
        back = (
            blue[top].mean() > 0.72 and min(sides.mean(0)) > 0.68 and blue.mean() < 0.86
        )
        if bright[top].mean() > 0.48 or back:
            return out | {"state": "occupied"}
        felt = view.felt if view else felt_palette(image)
        if felt is None:
            return out
        hue, sat, val = felt
        # Jade backs may be nearly the same hue as cloth. A bounded
        # rectangle with a different saturation/value on all four edges
        # is positive material evidence. A single edge is not a tile.
        if abs(float(np.median(H[top])) - hue) < 12:
            centre = q.mean(0)
            ring = np.vstack(
                [
                    centre + factor * ((q + np.roll(q, 1, axis=0)) * 0.5 - centre)
                    for factor in (0.78, 1.19)
                ]
            )
            ix, iy = np.rint(ring).astype(int).T
            if ix.min() >= 0 and iy.min() >= 0 and ix.max() < w and iy.max() < h:
                colors = image[iy, ix].astype(float)
                jumps = np.linalg.norm(colors[:4] - colors[4:], axis=1)
                if jumps.min() > 25 and colors[:4].std(axis=0).max() < 10:
                    return out | {"state": "occupied"}
        cloth = (
            cv2.inRange(
                hsv,
                (hue - 8, max(60, sat - 54), int(0.70 * val)),
                (hue + 8, sat + 56, int(1.28 * val)),
            )
            > 0
        )
        # A green back can fall inside the hue band. Reject hard internal
        # seams and patterned fabric even if the mean colour matches.
        delta = cv2.morphologyEx(V, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        # Exclude foreground skin, white edges, neighbouring backs and sleeves.
        # The fixed copper ring can adjoin a slot along the inner edge.
        guard = np.s_[r - u : r + r + 1, r - 2 * u : r + 2 * u + 1]
        rim = False
        if view and view.hub:
            centre, minor, major, angle = view.hub
            dx, dy = (x - centre[0], y - centre[1])
            theta = math.radians(angle - 90)
            c, s = math.cos(theta), math.sin(theta)
            rim = (
                0.65
                < 2 * math.hypot((c * dx + s * dy) / major, (c * dy - s * dx) / minor)
                < 1.32
            )
        metal = (H >= 12) & (H < 20) & (S > 135) & (V < 211) if rim else False
        skin = (H < 28) & (S > 55) & (V > 142) & np.logical_not(metal)
        if skin[guard].sum() > 2 or (bright | blue)[top].mean() > 0.06:
            return out | {"state": "occluded"}
        footprint = np.s_[r + round(0.30 * scale) :, r - u : r + u + 1]
        core = np.s_[r + round(0.39 * scale) :, r - u : r + u + 1]
        fraction = float(cloth[footprint].mean())
        out.update(
            felt=round(fraction, 3),
            guard=round(float(cloth[guard].mean()), 3),
            height_band=[round(0.30 * scale, 2), r],
        )
        inset = ((H < 28) & (V < 162) & (S >= 25)) | metal
        clear_rim = (
            rim
            and (cloth | inset)[guard].mean() > 0.91
            and inset[top].mean() > 0.65
            and cloth[guard].mean() > 0.23
        )
        if (
            (
                fraction >= 0.85
                and cloth[guard].mean() >= 0.76
                or clear_rim
                and fraction >= 0.60
            )
            and cloth[core].mean() >= 0.94
            and V[core].std() < 10
            and (delta[core] > 23).mean() < 0.16
            and (bright | blue)[guard].mean() < 0.05
        ):
            return out | {"state": "clear_empty"}
        return out | {"state": "occluded" if cloth[guard].mean() < 0.8 else "unknown"}


def benchmark(a, b, tracker):
    """One second baseline. Hold out entire physical face centres BEFORE RANSAC.

    Identical test set across ablations. Never threshold on held-out residuals.
    """
    ids = [i for i in tracker.common(a, b) if a.anchors[i].zone != "wall"]
    # Rotate the offset so the first column in a row-major track list is
    # not systematically held out. The split depends on no fitted value.
    held = ids[b.frame % min(5, len(ids)) :: 5] if ids else []
    # Multiple detections of a single physical centre cannot be split
    # between training and test. Remove overlapping aliases from the fit.
    exclude = {
        i
        for i in ids
        for j in held
        if any(
            math.dist(v.anchors[i].p, v.anchors[j].p) < 0.55 * v.anchors[j].width
            for v in (a, b)
        )
    }
    scores = {}
    for method in METHODS:
        reg = tracker.register(a, b, method, exclude)
        test = [i for i in held if reg.local(a.anchors[i].p, a.anchors[i].size)]
        errors = []
        if test:
            pts = project(reg.H, [a.anchors[i].p for i in test])
            errors = [
                math.dist(p, b.anchors[i].p) / b.anchors[i].width
                for p, i in zip(pts, test)
            ]
        scores[method] = {"model": reg.model, "errors": errors, "ids": test}
    shared = set(held).intersection(*(scores[m]["ids"] for m in METHODS))
    for item in scores.values():
        item["shared"] = [
            v for i, v in zip(item.pop("ids"), item["errors"]) if i in shared
        ]
    return scores


def seat_point(view, t):
    """Rectify a neighbourhood around a measured circular table inset.

    The ratio of apparent axes estimates local foreshortening. Use the
    long direction of a rectified tile to resolve corner ambiguity. A score
    from the region detector is a veto, never the geometric classifier.
    """
    if not view.hub or t.zone != "river" or len(t.votes) != 4 or not t.direct:
        return None
    centre, minor, major, angle = view.hub
    theta = math.radians(angle - 90)
    c, s = math.cos(theta), math.sin(theta)
    axes = np.array([[2 * c / major, 2 * s / major], [-2 * s / minor, 2 * c / minor]])
    # The table centre lies below the top plane in the image.
    x, y = axes @ (t.p + [0, 0.48 * t.size] - centre)
    lengths = np.linalg.norm(axes @ np.diff(t.q[:3], axis=0).T, axis=0)
    long = axes @ np.diff(t.q[:3], axis=0)[lengths.argmax()]
    if (
        min(lengths) < 0.17
        or max(lengths) < 1.08 * min(lengths)
        or max(abs(x), abs(y)) > 3.6
    ):
        return None
    if abs(long[1]) > 1.6 * abs(long[0]) and abs(y) > 0.25:
        seat = 2 if y < 0 else 0
    elif abs(long[0]) > 1.6 * abs(long[1]) and abs(x) > 0.25:
        seat = 3 if x < 0 else 1
    else:
        return None
    if t.votes[seat] < 0.88:
        return None
    return {
        "frame": view.frame,
        "seat": seat,
        "table_xy": [round(float(x), 3), round(float(y), 3)],
        "image_xy": t.p.astype(float).round(2).tolist(),
        "vote": t.votes[seat],
    }


def candidates(history, now, tracker):
    """Unverified position challenges. Keep the original action and all gates intact."""
    for i, t in now.patches.items():
        point = seat_point(now, t)
        if not point:
            continue
        same = []
        for old in reversed(history):
            u = old.patches.get(i)
            if not u or u.zone != t.zone or u.code != t.code or not u.direct:
                break
            same.append((old, u))
        if len(same) < 3:
            continue
        first, origin = same[-1]
        if origin.seat is None or origin.seat == point["seat"]:
            continue
        readings = [seat_point(v, z) for v, z in same[:2][::-1]] + [point]
        if not all(
            d
            and d["seat"] == point["seat"]
            and math.dist(d["table_xy"], point["table_xy"]) < 0.24
            for d in readings
        ):
            continue
        reg = tracker.register(first, now, exclude=(i,))
        if not reg.local(origin.p, origin.size):
            continue
        residual = math.dist(project(reg.H, [origin.p])[0], t.p) / t.width
        if residual > 0.18 or any(
            j != i and math.dist(k.p, t.p) < 0.56 * t.size
            for j, k in now.patches.items()
        ):
            continue
        yield {
            "id": i,
            "code": t.code,
            "from_seat": origin.seat,
            "seat": point["seat"],
            "start": first.frame,
            "frame": now.frame,
            "segment": now.segment,
            "reads": readings,
            "anchors": reg.support,
            "error": round(residual, 4),
        }


def proposal(proof, play):
    """Binding is separate from reconstruction. The caller supplies a ledger key.

    V22.6 still owes unique source, continuity and legal sequence, including
    dependencies. EventBook deliberately ignores this unverified envelope.
    """
    if (play["id"], play["code"], play["seat"]) != (
        proof["id"],
        proof["code"],
        proof["from_seat"],
    ) or not (
        proof["start"] <= play["frame"] <= proof["frame"]
        and play["segment"] == proof["segment"]
    ):
        return None
    return {
        "revision_id": f"table-{proof['segment']}-{proof['id']}-{proof['frame']}",
        "kind": "seat_rechecked",
        "target_key": f"play-{proof['id']}",
        "occurred_frame": play["frame"],
        "evidence_frame": proof["frame"],
        "segment": proof["segment"],
        "invalidated_by": [],
        "payload": {k: proof[k] for k in ("id", "code", "from_seat", "seat")},
        "basis": {
            "verified": False,
            "position": proof,
            "needs": ["continuity", "order", "dependencies"],
        },
    }


def compact_melds(view, history=()):
    """Deduplicate same-frame overlapping reads before associating across time.

    Use the short projected pitch of a foreshortened row, not patch area.
    An unresolved fifth read cannot supply another physical position.
    """
    groups = defaultdict(list)
    for p in view.patches.values():
        if p.zone == "meld" and p.seat is not None and p.direct:
            groups[p.seat, p.code].append(p)
    result = []
    for (seat, code), items in groups.items():
        if len(items) < 2:
            continue
        xy = np.array([i.p for i in items])
        _, _, axes = np.linalg.svd(xy - xy.mean(0), full_matrices=False)
        u = (xy - xy.mean(0)) @ axes.T
        span = float(np.ptp(u[:, 0]))
        pitch = float(np.median([t.width for t in items]))
        if span < 0.60 * pitch or np.ptp(u[:, 1]) > 0.64 * pitch:
            continue
        slots = []
        # Under a steep view the projected short side may be strongly skewed.
        # Merge the closest overlap first, so traversal order cannot count it twice.
        clusters = [[int(j)] for j in u[:, 0].argsort()]
        while len(clusters) > 1:
            gaps = [
                float(u[b[0], 0] - u[a[-1], 0]) for a, b in itertools.pairwise(clusters)
            ]
            j = int(np.argmin(gaps))
            if gaps[j] >= 0.50 * pitch:
                break
            l, r = clusters[j : j + 2]
            if u[r[-1], 0] - u[l[0], 0] > 0.63 * pitch:
                break
            clusters[j : j + 2] = [l + r]
        # A fifth ambiguous centre may straddle two adjacent boxes. Require
        # two prior co-visible four-position rows and positive overlap, and
        # preserve the ambiguity separately (never count a fifth position).
        unresolved = []
        if len(clusters) > 4 and len(history) >= 2:
            stable = [
                j
                for j, t in enumerate(items)
                if all(
                    (old := v.patches.get(t.id))
                    and old.direct
                    and old.code == code
                    and old.zone == "meld"
                    and old.seat == seat
                    for v in list(history)[-2:]
                )
            ]
            if len(stable) == 4 and all(len(g) == 1 for g in clusters):
                extra = [j for j in range(len(items)) if j not in stable]
                if all(
                    any(
                        cv2.intersectConvexConvex(items[j].q, items[k].q)[0]
                        > 0.22 * items[j].size ** 2
                        for k in stable
                    )
                    for j in extra
                ):
                    clusters = [g for g in clusters if g[0] in stable]
                    unresolved = [items[j].id for j in extra]
        for cluster in clusters:
            slots.append(
                {
                    "ids": sorted(items[j].id for j in cluster),
                    "xy": np.mean(xy[cluster], 0, dtype=float).round(2).tolist(),
                }
            )
        gaps = [math.dist(a["xy"], b["xy"]) for a, b in itertools.pairwise(slots)]
        regular = bool(
            gaps
            and len(slots) <= 4
            and max(gaps) < 1.9 * min(gaps)
            and max(gaps) < 1.65 * pitch
        )
        result.append(
            {
                "frame": view.frame,
                "seat": seat,
                "code": code,
                "positions": slots,
                "regular": regular,
                "ambiguous": unresolved,
            }
        )
    return result


def reconstruct(history, now, image, seconds, tracker):
    """Rebuild a set of local patches from a bounded prefix, never the book.

    No pose or occupancy survives the left window boundary. Re-anchor each
    query at its latest direct observation in the same zone. A move to meld
    does NOT replace the old river query. Re-test pixels at t even across ID
    changes. Do not accumulate these per-origin answers as tile counts.
    """
    if any(v.frame >= now.frame or v.ms >= now.ms for v in history):
        raise ValueError("future or out-of-order input")
    recent = [
        v
        for v in history
        if v.segment == now.segment and now.ms - v.ms < seconds * 1000
    ]
    origins = {}
    for v in recent:
        for i, t in v.patches.items():
            if t.direct and t.grounded:
                origins[t.zone, i] = (v, t)
    regs = {}
    witness = SlotOccupancyWitness()
    answers = []
    for (zone, i), (v, t) in origins.items():
        if v.frame not in regs:
            regs[v.frame] = tracker.register(v, now)
        reg = regs[v.frame]
        current = now.patches.get(i)
        if (
            current
            and current.zone == zone
            and i in v.anchors
            and i in now.anchors
            and reg.registration_valid
            and math.dist(project(reg.H, [t.p])[0], current.p) > 0.25 * current.width
        ):
            reg = tracker.register(v, now, exclude=(i,))
        evidence = witness.check(image, t.q, reg, now)
        # The last look can have worse anchor coverage than the preceding
        # one. Only retry a failed pose, never shop for a different pixel
        # verdict. Prove the two origins coincide without this track first.
        if (
            zone == "river"
            and not evidence["registration_valid"]
            and (current is None or current.zone != zone)
        ):
            for old in reversed(recent):
                if old.frame >= v.frame:
                    continue
                if v.ms - old.ms > 600:
                    break
                other = old.patches.get(i)
                if not (
                    other
                    and other.direct
                    and other.grounded
                    and other.zone == zone
                    and other.code == t.code
                ):
                    continue
                if old.frame not in regs:
                    regs[old.frame] = tracker.register(old, now)
                alt = regs[old.frame]
                if not alt.local(other.p, other.size):
                    continue
                bridge = tracker.register(old, v, exclude=(i,))
                if (
                    bridge.local(other.p, other.size)
                    and math.dist(project(bridge.H, [other.p])[0], t.p) < 0.18 * t.width
                ):
                    evidence = witness.check(image, other.q, alt, now)
                    evidence["rechecked_at"] = v.frame
                    v, t = old, other
                    break
        if evidence["state"] == "clear_empty":
            # A positive detection may veto an apparent hole, never prove it.
            nearby = [
                z
                for z in now.patches.values()
                if math.dist(z.p, evidence["xy"]) < 0.60 * evidence["scale"]
            ]
            if nearby:
                evidence["state"] = "unknown"
        answers.append(
            dict(
                frame=now.frame,
                origin=v.frame,
                ref=i,
                zone=zone,
                origin_xy=t.p.astype(float).round(2).tolist(),
                code=t.code,
                **evidence,
            )
        )
    return answers


def local_map(now, answers):
    """Associate in the destination chart, never by the union of track IDs.

    Only report a face at a distinct current patch with direct and earlier
    positional support. Keep conflicts unnamed. An empty patch is a separate
    observation, never an instruction to remove or move any tile.
    """
    cells = []
    for t in now.patches.values():
        if not t.direct:
            continue
        hit = [
            c
            for c in cells
            if c["zone"] == t.zone
            and math.dist(c["xy"], t.p) < 0.53 * min(t.width, c["width"])
        ]
        if not hit:
            cells.append(
                {
                    "zone": t.zone,
                    "seat": t.seat,
                    "xy": t.p.astype(float).round(2).tolist(),
                    "width": t.width,
                    "ids": [t.id],
                    "code": t.code,
                    "origins": [],
                }
            )
        else:
            for c in hit:
                c["ids"].append(t.id)
                if t.code != c["code"] or len(hit) > 1:
                    c["code"] = None
    for a in answers:
        if a["state"] != "occupied":
            continue
        hit = [
            c
            for c in cells
            if c["zone"] == a["zone"]
            and math.dist(c["xy"], a["xy"]) < 0.45 * c["width"]
        ]
        if len(hit) == 1:
            c = hit[0]
            c["origins"].append((a["origin"], a["ref"]))
            if c["code"] != a["code"]:
                c["code"] = None
    return [c for c in cells if c["origins"]]


def new_landings(history, images, now, tracker):
    """Test previous bare cloth at a newly stable centre. No action labels."""
    if len(history) < 4:
        return []
    last = history[-1]
    out = []
    for i, t in now.patches.items():
        u = last.patches.get(i)
        if not (
            t.zone == "river"
            and u
            and u.zone == "river"
            and u.code == t.code
            and t.direct
            and not any(
                i in v.patches and v.patches[i].zone == "river"
                for v in list(history)[-12:-1]
            )
        ):
            continue
        reg = tracker.register(last, now, exclude=(i,))
        if (
            not reg.local(u.p, u.size)
            or math.dist(project(reg.H, [u.p])[0], t.p) > 0.2 * t.width
        ):
            continue
        for v, im in reversed(list(zip(list(history)[-len(images) :], images))[:-2]):
            fit = tracker.register(v, now, exclude=(i,))
            if not fit.registration_valid:
                continue
            old = project(np.linalg.inv(fit.H), t.q)
            if not fit.local(old.mean(0), t.size):
                continue
            local = Registration(np.eye(3), fit.support, fit.error, fit.model)
            obs = SlotOccupancyWitness().check(im, old, local, v)
            if obs["state"] == "clear_empty":
                out.append(
                    {
                        "frame": now.frame,
                        "first": last.frame,
                        "bare": v.frame,
                        "id": i,
                        "code": t.code,
                        "xy": t.p.astype(float).round(2).tolist(),
                    }
                )
                break
    return out


def receiver_leads(history, now, answers, cells, seconds):
    """Simultaneous re-check of a clear origin and a newly observed receiver.

    These are co-visible alternatives, not an assignment. Suppress previously
    present same-seat groups even if the whole row has changed track numbers.
    """
    leads = []
    for a in answers:
        if a["state"] != "clear_empty" or a["zone"] != "river":
            continue
        spots = [
            c
            for c in cells
            if c["zone"] == "meld"
            and c["code"] == a["code"]
            and c["seat"] is not None
            and all(f > a["origin"] for f, _ in c["origins"])
        ]
        if not spots:
            continue
        prior_seats = {
            z.seat
            for v in history
            if v.frame <= a["origin"] and now.ms - v.ms < 1000 * seconds
            for z in v.patches.values()
            if z.zone == "meld" and z.code == a["code"]
        }
        new = [c for c in spots if c["seat"] not in prior_seats]
        if new:
            leads.append(
                {
                    "frame": now.frame,
                    "origin": a["origin"],
                    "ref": a["ref"],
                    "spots": new,
                }
            )
    return leads


def stream(video, tracks, stop=None, start=0):
    """Read one observational row and its image at a time, up to stop inclusive."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(video)
    try:
        with gzip.open(tracks, "rb") as data:
            f = 0
            while stop is None or f <= stop:
                line = data.readline()
                if not line:
                    if cap.grab():
                        raise ValueError("observations end before video")
                    break
                if f < start:
                    if not cap.grab():
                        raise ValueError("short video")
                else:
                    row = json.loads(line)
                    ok, image = cap.read()
                    if (
                        not ok
                        or row["frame"] != f
                        or list(image.shape[1::-1]) != row["size"]
                    ):
                        raise ValueError(f"unaligned frame {f}")
                    yield row, image
                f += 1
    finally:
        cap.release()


def replay(pairs, windows=WINDOWS, compare=True):
    """Only this function sees the live stream. Store no references to future data."""
    history = deque()
    images = deque(maxlen=10)
    tracker = TablePlaneTracker()
    for row, image in pairs:
        t0 = time.perf_counter()
        if history:
            prev = history[-1]
            if row.get("reset") or prev.segment != row.get("segment", 0):
                history.clear()
            elif row["frame"] <= prev.frame or row["t_ms"] <= prev.ms:
                raise ValueError("non-monotone stream")
            elif row["t_ms"] - prev.ms > 450 or row["frame"] > prev.frame + 1:
                history.clear()
        if not history:
            images.clear()
        now = observe(row, image)
        while history and now.ms - history[0].ms >= 12000:
            history.popleft()
        reg = None
        if compare and len(history) >= 5 and history[-5].patches:
            reg = benchmark(history[-5], now, tracker)
        signals = []
        if len(history) >= 2:
            for seat in (1, 2, 3):
                if (
                    now.flip[seat, "face"] >= 5
                    and history[-1].flip[seat, "face"] >= 5
                    and any(v.flip[seat, "back"] >= 5 for v in list(history)[-14:-1])
                ):
                    signals.append(seat)
        base = {
            "frame": now.frame,
            "registration": reg,
            "flip": signals,
            "landings": new_landings(history, images, now, tracker),
            "melds": compact_melds(now, history),
            "challenges": list(candidates(list(history)[-14:], now, tracker)),
            "reads": [
                (i, t.zone, t.code, *map(float, t.p), t.size, t.direct)
                for i, t in now.patches.items()
            ],
        }
        base["ms"] = (time.perf_counter() - t0) * 1000
        recon, timing, maps, leads = {}, {}, {}, {}
        for sec in windows:
            t = time.perf_counter()
            recon[sec] = reconstruct(history, now, image, sec, tracker)
            maps[sec] = local_map(now, recon[sec])
            leads[sec] = receiver_leads(history, now, recon[sec], maps[sec], sec)
            timing[sec] = 1000 * (time.perf_counter() - t)
        history.append(now)
        images.append(image)
        yield base | {"windows": recon, "cost": timing, "maps": maps, "leads": leads}


# -------- Offline scoring. No object below is passed back into replay. --------


def stats(values):
    if not values:
        return {"n": 0, "p50": None, "p95": None}
    p, q = np.percentile(values, [50, 95])
    return {"n": len(values), "p50": round(float(p), 5), "p95": round(float(q), 5)}


def rate(n, d):
    return round(n / d, 5) if d else None


def registrations(pairs):
    result = {}
    paired = [r for r in pairs if r["faces"]["shared"]]
    for m in METHODS:
        errors = [e for r in pairs for e in r[m]["errors"]]
        ok = sum(bool(r[m]["errors"]) for r in pairs)
        result[m] = dict(
            attempts=len(pairs),
            valid=ok,
            coverage=rate(ok, len(pairs)),
            models=dict(Counter(r[m]["model"] for r in pairs)),
            **stats(errors),
            common_pairs=len(paired),
            common=stats([e for r in paired for e in r[m]["shared"]]),
        )
    return result


def reference(path, events):
    """All PLAYs, including unobservable ones. Link CHI by physical source,
    not the *middle* code of the run. No hidden faces or camera parameters.
    """
    plays = {e["tiles"][0]: e for e in events if e["action"] == "PLAY"}
    calls = {
        e["tiles"][0]: e
        for e in events
        if e["action"] in ("CHI", "PENG", "GANG") and "source" in e
    }
    assert calls.keys() <= plays.keys()
    slots = {
        i: {
            "play": round(e["end"] * 5),
            "code": e["code"],
            "seat": e["seat"],
            "call": calls[i]["action"] if i in calls else None,
            "deadline": math.floor(calls[i]["end"] * 5) if i in calls else None,
            "first_river": None,
            "away": None,
        }
        for i, e in plays.items()
    }
    frames = []
    with (path / "frames.jsonl").open() as fp:
        for f, line in enumerate(fp):
            frame = json.loads(line)
            assert f == frame["frame"]
            pos = {}
            for t in frame["tiles"]:
                i = t["id"]
                if i not in plays or t["zone"] != "river":
                    continue
                q = np.float32(t["quad_px"])
                pos[i] = (q.mean(0), math.sqrt(cv2.contourArea(q)))
                if slots[i]["first_river"] is None:
                    slots[i]["first_river"] = f
            for i in calls:
                if (
                    i not in pos
                    and slots[i]["first_river"] is not None
                    and slots[i]["away"] is None
                ):
                    slots[i]["away"] = f
            frames.append(pos)
    return slots, frames


def match(positions, xy):
    # No code or seat filter: a false empty with a wrong label still counts.
    near = [i for i, (p, w) in positions.items() if math.dist(p, xy) < 0.45 * w]
    return near[0] if len(near) == 1 else None


def score_window(rows, seconds, slots, frames, old_links):
    evidence = defaultdict(list)
    unmapped = []
    mapped = Counter()
    linked = {}
    receivers = {}
    for row in rows:
        f = row["frame"]
        for i, z, code, x, y, size, direct in row["reads"]:
            if z == "river" and direct:
                linked[f, i] = match(frames[f], (x, y))
        for a in row["windows"][seconds]:
            if a["zone"] != "river":
                continue
            i = linked.get((a["origin"], a["ref"]))
            if i is not None:
                evidence[i].append(a)
            elif a["state"] == "clear_empty":
                unmapped.append(a)
        for lead in row["leads"][seconds]:
            i = linked.get((lead["origin"], lead["ref"]))
            if i is not None:
                receivers.setdefault(i, lead)
        used = set()
        for c in row["maps"][seconds]:
            if c["zone"] != "river" or not c["code"]:
                continue
            mapped["predicted"] += 1
            i = match(frames[f], c["xy"])
            if i is not None and i not in used and slots[i]["code"] == c["code"]:
                mapped["correct"] += 1
                used.add(i)
        mapped["truth"] += len(frames[f])
    details = []
    for i, slot in slots.items():
        answers = evidence[i]
        away = slot["away"]
        clear = [a for a in answers if a["state"] == "clear_empty"]
        early = [a for a in clear if away is None or a["frame"] < away]
        good = [a for a in clear if away is not None and a["frame"] >= away]
        first = good[0] if good else None
        first_valid = next((a for a in answers if a["registration_valid"]), None)
        occupied = [a["frame"] for a in answers if a["state"] == "occupied"]
        same = []
        if away is not None:
            for j, z in slots.items():
                if j == i or z["code"] != slot["code"] or j not in frames[away]:
                    continue
                checks = [a for a in evidence[j] if a["frame"] >= away]
                same.append(
                    {
                        "play": z["play"],
                        "states": dict(Counter(a["state"] for a in checks)),
                        "at_first": [
                            a for a in checks if first and a["frame"] == first["frame"]
                        ],
                        "occupied_frames": sorted(
                            {a["frame"] for a in checks if a["state"] == "occupied"}
                        )[:15],
                    }
                )
        after = [
            a for a in answers if away is not None and away - 2 <= a["frame"] < away + 6
        ]
        old = min(
            (
                f
                for f, ref in old_links
                if first
                and ref == first["ref"]
                and first["origin"] <= f <= slot["deadline"]
            ),
            default=None,
        )
        details.append(
            slot
            | {
                "first": first,
                "on_time": bool(first and first["frame"] <= slot["deadline"]),
                "old_same_id_river_to_meld": old,
                "first_valid": first_valid,
                "receiver_lead": receivers.get(i),
                "states": dict(Counter(a["state"] for a in answers)),
                "first_occupied": min(occupied, default=None),
                "last_occupied": max(occupied, default=None),
                "false_count": len(early),
                "false_first": early[0] if early else None,
                "same": same,
                "transition": after,
            }
        )
    return {
        "slots": details,
        "unmatched_clear": len(unmapped),
        "examples": unmapped[:2],
        "map_counts": dict(mapped),
        "ms": stats([r["cost"][seconds] for r in rows]),
    }


def summary(results):
    slots = [s for g in results for s in g["slots"]]
    taken = [s for s in slots if s["call"]]
    kept = [s for s in slots if not s["call"]]
    wrong = sum(bool(s["false_count"]) for s in kept)
    ontime = sum(s["on_time"] for s in taken)
    covered = sum(s["first_occupied"] is not None for s in kept)
    counts = Counter()
    for g in results:
        counts.update(g["map_counts"])
    return {
        "taken": len(taken),
        "on_time": ontime,
        "recall": rate(ontime, len(taken)),
        "chi_peng": sum(s["call"] in ("CHI", "PENG") for s in taken),
        "chi_peng_on_time": sum(
            s["on_time"] for s in taken if s["call"] in ("CHI", "PENG")
        ),
        "eventual": sum(bool(s["first"]) for s in taken),
        "kept": len(kept),
        "kept_occupied": covered,
        "false_empty": wrong,
        "false_rate": rate(wrong, len(kept)),
        "premature": sum(s["false_count"] for s in taken),
        "with_receiver": sum(bool(s["receiver_lead"]) for s in taken),
        "no_old_link": sum(
            s["on_time"] and s["old_same_id_river_to_meld"] is None for s in taken
        ),
        "unmatched_clear": sum(g["unmatched_clear"] for g in results),
        "by_action": {
            a: [
                sum(s["on_time"] for s in taken if s["call"] == a),
                sum(s["call"] == a for s in taken),
            ]
            for a in ("CHI", "PENG", "GANG")
        },
        "map_counts": dict(counts),
        "map_wrong": counts["predicted"] - counts["correct"],
    }


def case_studies(seed, rows, events, tracks):
    out = {}
    melds = [m for r in rows for m in r["melds"]]
    if seed == 3690766:
        # This join is for a protocol example only. It cannot affect inference.
        p = next((p for r in rows for p in r["challenges"] if p["code"] == "T1"), None)
        if p:
            with gzip.open(tracks) as fp:
                for raw in itertools.islice(fp, p["frame"] + 1):
                    r = json.loads(raw)
                    for c in r["changes"]:
                        if c["kind"] == "discard" and c["id"] == p["id"]:
                            out["proposal"] = proposal(
                                p, c | {"frame": r["frame"], "segment": r["segment"]}
                            )
    if seed in (3570908, 3771407):
        code, seat = ("W4", 0) if seed == 3570908 else ("B6", 3)
        seq = [m for m in melds if m["code"] == code and m["seat"] == seat]
        out["meld"] = {
            n: next((m for m in seq if m["regular"] and len(m["positions"]) == n), None)
            for n in (3, 4)
        }
        out["reprojected"] = {}
        for n in (3, 4):
            for m in seq:
                if not m["regular"] or len(m["positions"]) != n:
                    continue
                cells = [
                    c
                    for c in rows[m["frame"]]["maps"][3]
                    if (c["zone"], c["code"], c["seat"]) == ("meld", code, seat)
                ]
                if len(cells) == n and all(
                    sum(bool(set(c["ids"]) & set(z["ids"])) for c in cells) == 1
                    for z in m["positions"]
                ):
                    out["reprojected"][n] = {"frame": m["frame"], "cells": cells}
                    break
        out["reads"] = {
            r["frame"]: [t[0] for t in r["reads"] if t[1:3] == ("meld", code)]
            for r in rows
            if any(t[1:3] == ("meld", code) for t in r["reads"])
        }
        out["non_direct"] = [
            {"frame": r["frame"], "id": i, "xy": [round(x, 2), round(y, 2)]}
            for r in rows
            for i, z, c, x, y, _, direct in r["reads"]
            if z == "meld" and c == code and not direct
        ]
        if seed == 3771407:
            out["review"] = [
                m for m in seq if m["frame"] in (546, 547, 643, 644, 711, 712)
            ]
            out["late_max"] = max(
                (len(m["positions"]) for m in seq if m["frame"] >= 712), default=0
            )
            out["late_620"] = [
                f for f, ids in out["reads"].items() if f >= 712 and 620 in ids
            ]
    plays = [e for e in events if e["action"] == "PLAY"]
    out["gaps"] = []
    for x, y in itertools.pairwise(plays):
        dt = y["end"] - x["end"]
        if dt < 5:
            continue
        a, b = round(x["end"] * 5), round(y["end"] * 5)
        out["gaps"].append(
            {
                "start": a,
                "end": b,
                "seconds": round(dt, 3),
                "flip": [
                    {"frame": r["frame"], "seats": r["flip"]}
                    for r in rows[a + 1 : b]
                    if r["flip"]
                ],
                "start_landings": [
                    d for r in rows[a + 1 : a + 6] for d in r["landings"]
                ],
                "interior_landings": [
                    d for r in rows[a + 6 : b] for d in r["landings"]
                ],
                "next_landings": [d for r in rows[b : b + 6] for d in r["landings"]],
            }
        )
    return out


def score_clip(path, tracks, rows):
    meta = json.loads((path / "events.json").read_text())
    config = meta["config"]
    slots, frames = reference(path, meta["events"])
    assert len(rows) == len(frames) == meta["video"]["frames"]
    for v in slots.values():
        v["seat"] = (v["seat"] - config["seat"]) % 4
    # V21 transfer comparison is an offline diagnostic after the last output.
    with gzip.open(tracks) as fp:
        old_links = [
            (row["frame"], u["id"])
            for line in fp
            for row in (json.loads(line),)
            for u in row["memory"]["updates"]
            if u["kind"] == "river_to_meld"
        ]
    windows = {s: score_window(rows, s, slots, frames, old_links) for s in WINDOWS}
    return {
        "seed": config["seed"],
        "clip": path.name,
        "view": config["seat"],
        "group": "legacy" if path.parent.parent == OLD else path.parent.name,
        "frames": len(rows),
        "per_window": {s: summary([windows[s]]) for s in WINDOWS},
        "windows": windows,
        "base_ms": stats([r["ms"] for r in rows]),
        "study": case_studies(config["seed"], rows, meta["events"], tracks),
        "paired": [r["registration"] for r in rows if r["registration"]],
        "costs": {s: [r["cost"][s] for r in rows] for s in WINDOWS},
    }


def evaluate(folder):
    cv2.setNumThreads(1)
    start = time.perf_counter()
    path = Path(folder)
    tracks = (
        path.parent.parent
        / "sealed"
        / path.name
        / ("v19.tracks.gz" if path.parent.parent == OLD else "candidate.tracks.gz")
    )
    rows = list(replay(stream(path / "video.mp4", tracks)))
    elapsed = time.perf_counter() - start
    result = score_clip(path, tracks, rows)
    result["replay_s"] = round(elapsed, 3)
    result["wall_s"] = round(time.perf_counter() - start, 3)
    result["registration"] = registrations(result["paired"])
    print(
        result["seed"], result["wall_s"], summary([result["windows"][12]]), flush=True
    )
    return result


def audit(out):
    from concurrent.futures import ProcessPoolExecutor

    start = time.perf_counter()
    paths = [
        p.parent
        for sub in ("rounds", "repeat", "stress")
        for p in sorted((NEW / sub).glob("*/video.mp4"))
    ]
    if len(paths) != 20:
        raise ValueError("expected all 20 V21 clips")
    paths.append(OLD / "repeat/2c4dfe9ad6b6428f")
    with ProcessPoolExecutor(max_workers=5) as pool:
        games = list(pool.map(evaluate, paths))
    group = [g for g in games if g["group"] in ("rounds", "repeat")]
    assert len(group) == 16
    totals = {}
    for sec in WINDOWS:
        totals[sec] = summary([g["windows"][sec] for g in group])
        totals[sec]["ms"] = stats([m for g in group for m in g["costs"][sec]])
    reg = {
        v: registrations(
            [r for g in group if v == "all" or v == g["view"] for r in g["paired"]]
        )
        for v in ("all", 0, 1, 2, 3)
    }
    for game in games:
        del game["paired"], game["costs"]
    result = {
        "protocol": {
            "primary": "Group A rounds + repeat, 6 seconds",
            "fps": 5,
            "deadline": "floor(call.end * fps), zero based, inclusive",
            "windows": "(t - duration, t]",
            "unit": "Euclidean pixel error / shorter projected side of held-out tile",
            "registration_lag_frames": 5,
            "registration_trial_p95": 0.25,
            "output": "local evidence only, no ledger edits",
        },
        "elapsed_s": round(time.perf_counter() - start, 3),
        "windows": totals,
        "registration": reg,
        "games": games,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "table_audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    (out / "report.md").write_text(report(result))
    print(reg["all"], totals, result["elapsed_s"])
    return result


def report(result):
    games = {g["seed"]: g for g in result["games"]}
    group = [g for g in games.values() if g["group"] in ("rounds", "repeat")]
    win = result["windows"]
    m = win[6]
    reg = result["registration"]
    out = [
        "# 明局 V22.5　桌面局部配准与原位空缺复核",
        "",
        (
            f"常规 A 组 16 盘共 {sum(g['frames'] for g in group):,} 帧。按 6 秒窗，"
            f"吃碰按时检出 **{m['chi_peng_on_time']}/{m['chi_peng']}**，计入明杠后为 "
            f"**{m['on_time']}/{m['taken']}**。留河误空 **{m['false_empty']}/{m['kept']}**。"
            "这是已开分的合成原片开发验证。未改牌谱、未自动消账或解除暂停。"
        ),
        "",
        "## 配准比较",
        "",
        (
            "按原片零基帧号，1024×576，每秒 5 帧。以一秒前有公开牌读数的全部帧对为分母，"
            "缺少可用留出点也计失败。静止牌河、平放副露在两帧同区同号同面，排除推断链接、"
            "边界、运动和手牌。按帧轮换，每五个共同锚点留一个，重叠别名一起排除。"
            "验证点不参加拟合或质量筛选。误差为重投影中心欧氏距离除以目标图四边形的短边，单位为当地牌宽。"
        ),
        "",
        "|机位|拟合来源|可配准帧对|比例|留出点|P50|P95|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    labels = {"faces": "牌面", "background": "背景", "fusion": "融合"}
    for view, methods in reg.items():
        for k, v in methods.items():
            out.append(
                f"|{'合计' if view == 'all' else view}|{labels[k]}|{v['valid']}/{v['attempts']}|"
                f"{v['coverage']:.2%}|{v['n']}|{v['p50']:.4f}|{v['p95']:.4f}|"
            )
    a, b, c = [reg["all"][k]["common"] for k in METHODS]
    out += [
        "",
        (
            f"在三法均能投影的同一批 {a['n']:,} 个留出点上，牌面、背景、融合的 P95 分别为 "
            f"{a['p95']:.4f}、{b['p95']:.4f}、{c['p95']:.4f}。牌面和融合达到 0.25 试用线。"
            "仅用背景未达线，重复牌墙、遮挡与墙高差会带来不稳定性。融合扩大覆盖。"
        ),
        "",
        (
            "背景取静止牌墙背面与台呢包围的桌面线角，屏蔽所有牌框后做双向描述子比对，"
            "无纹理时放弃角点。RANSAC 后对内点归一化 DLT，必要时降到仿射。"
            "共线、病态、重投影残差大、过度外推、剧烈转动失配都输出未知。"
            "同一原位只在原图局部坐标系内重投影，不累计全桌姿态。"
        ),
        "",
        "## 各窗独立复算",
        "",
        (
            "以标注 PLAY 的实体为分母。吃按实际取走的来源牌匹配，碰转补杠不再取河牌。"
            "动作截止取吃、碰或明杠动画结束时已到达的最后一帧。未拍清、无框和失配均留在分母内。"
            "6 秒用于下文逐盘展示，三个窗均单独运行。专项 4 盘和旧开发反例另计。"
        ),
        "",
        "|秒|吃|碰|明杠|按时合计|最终检出|保留误空|取前误空帧次|未匹配空位帧次|有接收线索|重建 P50 / P95 毫秒|",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for sec, v in win.items():
        counts = "|".join(f"{n}/{d}" for n, d in v["by_action"].values())
        out.append(
            f"|{sec}|{counts}|{v['on_time']}/{v['taken']} ({v['recall']:.2%})|"
            f"{v['eventual']}/{v['taken']}|{v['false_empty']}/{v['kept']}|"
            f"{v['premature']}|{v['unmatched_clear']}|{v['with_receiver']}|"
            f"{v['ms']['p50']:.2f} / {v['ms']['p95']:.2f}|"
        )
    out += [
        "",
        (
            "从当前时刻往前取开左闭右的 3、6、12 秒。每个原位只留最近可信读数。"
            "若无法配准，可在同一窗口内回看此前 600 毫秒，经排除目标的配准证明为同一位置后重试。"
            "配准成功后即采纳该帧像素结论，遮挡不会触发改选其他位置。"
            "当前牌名须有当前直接读数和既往重投影占位支持，冲突留空。不同跟踪号落在同格只计一个位置。"
        ),
        "",
        "|秒|正确牌位帧次 / 全部真实河牌帧次|覆盖|错误或重复读数 / 有名输出|",
        "|---|---|---|---|",
    ]
    for sec, v in win.items():
        z = v["map_counts"]
        out.append(
            f"|{sec}|{z['correct']}/{z['truth']}|{z['correct'] / z['truth']:.2%}|"
            f"{v['map_wrong']}/{z['predicted']}|"
        )
    out += [
        "",
        (
            "上表核对位置和面值，包含出画河牌。读错或错位单列，不与误空混算。"
            "原位关联在回放结束后按原图中心距离小于标注牌面积平方根的 0.45 倍且唯一匹配，"
            "不按牌名或座位过滤。源帧无匹配的空位另计。"
            f"6 秒窗内 {m['kept_occupied']}/{m['kept']} 个保留槽至少有一次直接占用证据。"
        ),
        "",
        (
            "占用要求牌面或有界牌背。判空要求当前画面的台呢色域、亮度和低边缘密度，"
            "检查牌面投影、接触面和周边。斜视下将接触面向下取局部尺度的 0.30–0.60，"
            "属于合成镜头容差带，不是实测厚度标定。贴近圆盘时单独拟合外圈，金属边不算台呢，"
            "仍要求接触面核心至少 94% 台呢。手袖、邻牌侵入或截边记遮挡，出画、失配及曝光异常记未知。"
            "检测框只可阻止误空。空位仅说明原物不在原位。"
        ),
        "",
        "## 帧级复核",
        "",
    ]

    def taken(seed, code):
        return next(
            z
            for z in games[seed]["windows"][6]["slots"]
            if z["call"] and z["code"] == code
        )

    def show(e):
        return e["frame"] if e else "未确认"

    f = taken(3570908, "W4")
    p = f["first"]
    study = games[3570908]["study"]
    out += [
        (
            f"- **3570908**　左家四万第 {p['origin']} 帧读到，中心 {p['origin_xy']}。"
            f"第 381 帧遮挡，第 382 帧配准失效，第 **{p['frame']}** 帧首次明确露出台呢，"
            f"早于第 553 帧 {553 - p['frame']} 帧。投影 {p['xy']}，{p['support']} 个内点。"
            f"本人副露第 {show(f['receiver_lead'])} 帧出现新增同面位置。三张直接成行于第 "
            f"{show(study['meld'][3])} 帧，三个位置均重投影复核于第 {show(study['reprojected'].get(3))} 帧。"
            f"第 541 帧第四张 653 仍为推断链接，第 {show(study['meld'][4])} 帧四张直接成行，"
            f"第 {show(study['reprojected'].get(4))} 帧四个独立位置均复核。没有重复消耗来源，"
            "第 139 帧开局疑点未处理。"
        ),
    ]
    for seed, code, name in [
        (3740192, "T2", "二条"),
        (3740192, "B4", "四筒"),
        (3020534, "B8", "八筒"),
    ]:
        t = taken(seed, code)
        keep = t["same"][0]
        u = keep["states"]
        out.append(
            f"- **{seed}**　{name}后出槽第 **{show(t['first'])}** 帧露空，"
            f"第 {show(t['receiver_lead'])} 帧同时有接收线索。先出槽当帧仍为 occupied。"
            f"从取走时起，先出槽 {u.get('occupied', 0)} 次占用、{u.get('occluded', 0)} 次遮挡、"
            f"{u.get('unknown', 0)} 次未知、{u.get('clear_empty', 0)} 次误空。"
        )
    rev = games[3690766]["study"]["proposal"]
    proof = rev["basis"]["position"]
    kong = games[3771407]["study"]
    gap = next(g for g in games[3730543]["study"]["gaps"] if g["start"] == 625)
    gaps = [z for g in group for z in g["study"]["gaps"]]
    out += [
        (
            f"- **3690766**　一条属对家。第 415 帧读到，动作键 `{rev['target_key']}` 原登记第 "
            f"{rev['occurred_frame']} 帧。第 420–422 帧在圆盘半径归一化的局部坐标连续一致，"
            f"第 **{rev['evidence_frame']}** 帧位置 {proof['reads'][-1]['table_xy']}，排除目标后 "
            f"{proof['anchors']} 个内点，误差 {proof['error']} 牌宽。JSON 的 study.proposal 提供 "
            "`seat_rechecked` 候选，`basis.verified=false`。行动次序、依赖和身份连续性仍需 V22.6 验证。"
        ),
        (
            f"- **3771407**　右家六筒第 **{show(taken(3771407, 'B6')['first'])}** 帧原位露空。"
            f"左家四个直接位置首次成行在第 {show(kong['meld'][4])} 帧，全部跨帧复核在第 "
            f"{show(kong['reprojected'].get(4))} 帧。第 547 帧 485 和 539 重叠，第 644 帧 "
            "631 保留歧义，均只计四位。第 711 帧重新读到 734、739、738、740，"
            f"第 712–766 帧最多 {kong['late_max']} 位，旧号 620 再读 {len(kong['late_620'])} 次。"
            "不能据此直接改旧账。"
        ),
        (
            f"- **长间隔**　A 组相邻落地相隔至少 5 秒共 {len(gaps)} 段，"
            f"{sum(bool(g['flip']) for g in gaps)} 段有整排翻面信号。"
            f"首秒单列，之后到下一次落地前有 {sum(len(g['interior_landings']) for g in gaps)} 次新落点信号。"
            f"专项 3730543 第 625–653 帧间隔 {gap['seconds']} 秒。第 627 帧确认起点七条，"
            f"第 {gap['flip'][0]['frame']} 帧出现对家牌排翻面，第 655 帧确认终点二筒。"
            "翻面只取对手手牌区背面到正面的数量变化，不读取暗牌。新落点要求此前露布且两次位置一致。"
            "未检出不能证明期间没有动作。"
        ),
        "",
        "## 常规逐盘",
        "",
        "|盘|按时 / 被取|误空 / 留河|迟到（首次帧）|窗内未确认（落地帧）|",
        "|---|---|---|---|---|",
    ]
    extra = []
    for g in group:
        info = g["windows"][6]
        counts = summary([info])
        late, missing = [], []
        for z in info["slots"]:
            if not z["call"]:
                continue
            if not z["first"]:
                missing.append(f"{z['code']}({z['play']})")
            elif not z["on_time"]:
                late.append(f"{z['code']}({show(z['first'])})")
            elif (
                z["old_same_id_river_to_meld"] is None
                and z["receiver_lead"]
                and z["receiver_lead"]["frame"] <= z["deadline"]
            ):
                extra.append(g["seed"])
        out.append(
            f"|{g['seed']}|{counts['on_time']}/{counts['taken']}|"
            f"{counts['false_empty']}/{counts['kept']}|{'、'.join(late) or '—'}|"
            f"{'、'.join(missing) or '—'}|"
        )
    out += [
        "",
        (
            f"按时露空的槽位中有 {m['no_old_link']} 个在期限内查不到原 V21 同跟踪号的 "
            f"`river_to_meld` 更新。其中 {len(extra)} 个来自 {len(set(extra))} 盘，期限内也有同帧接收区线索。"
            "该对照只比较证据，不代表旧系统没有其他取证途径，也不代表新增合格手。"
        ),
        "",
        "## 复算与边界",
        "",
        (
            f"本机 5 个回放进程，每个 OpenCV 单线程。共 {sum(g['frames'] for g in games.values()):,} 帧，"
            f"含解码、观测、对照和评分用时 {result['elapsed_s']:.2f} 秒。短窗毫秒数单计重建，"
            "不含共享特征提取和视频解码。逐盘开销、各槽首次有效与露空坐标、配准质量、"
            "接收候选和长间隔见 [table_audit.json](table_audit.json)。"
        ),
        "",
        (
            "运行端只看视频、时间和封存的底层检测。每盘完成后才读取 events.json、frames.jsonl "
            "评分和原有更新做对照。旧反例 3020534 使用 build/v184/new 原片与 v19.tracks.gz，"
            "其他 20 盘使用 build/v21/new 与 candidate.tracks.gz。"
        ),
        "",
        "```sh",
        ".venv/bin/python -B brain/vision/tiles/table_witness.py --out build/v22/05-table",
        ".venv/bin/python -B -m unittest brain.tests.test_table_witness brain.tests.test_v20 brain.tests.test_meld_evidence",
        "```",
        "",
    ]
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    audit(parser.parse_args().out)
