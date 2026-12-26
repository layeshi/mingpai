"""Second look at a small exposed set. Use independent detector peaks at two scales."""

from itertools import combinations

import cv2
import numpy as np
from features import CODES, rectify
from melds import public_face
from predict import intersection


def shape(t):
    quad = np.float32(t["quad"])
    return quad, quad.mean(0), cv2.contourArea(quad)


def detect(im, reader, offset, width):
    boxes = []
    for q, score, back, clear in reader._detect(im, width):
        if (
            score < 0.5
            or back >= 0.25
            or clear < 0.45
            or (q < 0).any()
            or (q >= [im.shape[1], im.shape[0]]).any()
        ):
            continue
        boxes.append((q, score))
    if not boxes:
        return []
    probs = reader.classify([rectify(im, q) for q, _ in boxes])
    out = []
    for (q, s), p in zip(boxes, probs, strict=True):
        k = int(p.argmax())
        if k < len(CODES) and p[k] >= 0.92:
            out.append(
                {
                    "quad": (q + offset).astype(float).round(2).tolist(),
                    "score": round(float(s), 4),
                    "code": CODES[k],
                    "confidence": round(float(p[k]), 4),
                }
            )
    return out


def agree(a, b):
    q, x, area = shape(a)
    v, y, size = shape(b)
    return (
        a["code"] == b["code"]
        and np.linalg.norm(x - y) < 0.32 * min(area, size) ** 0.5
        and intersection(q, v) > 0.52 * max(area, size)
    )


def scan(image, reader, centre):
    h, w = image.shape[:2]
    margin = np.rint(np.array([92, 61]) * (w / 1024)).astype(int)
    x, y = np.rint(centre).astype(int)
    left = max(0, x - margin[0])
    right = min(w, x + margin[0])
    top = max(0, y - margin[1])
    bottom = min(h, y + margin[1])
    if min(right - left, bottom - top) < 40:
        return []
    crop = image[top:bottom, left:right]
    offset = np.float32([left, top])
    first = detect(crop, reader, offset, 224)
    if not first:
        return []
    second = detect(crop, reader, offset, 320)
    return [t for t in first if any(agree(t, u) for u in second)]


class Focus:
    def __init__(self):
        self.anchor = None
        self.previous = {}
        self.serial = 0

    def remember(self, updates):
        for update in updates:
            if update["kind"] == "river_to_meld":
                self.anchor = update
                self.previous.clear()

    def step(self, row, image, reader):
        a = self.anchor
        if not a:
            return
        if row["t_ms"] - a["ms"] > 5500 or any(
            e["kind"] == "discard" for e in row["changes"]
        ):
            self.anchor = None
            self.previous.clear()
            return
        seat = a["seat"]
        group = {
            t["id"]: t for t in row["tiles"] if public_face(t) and t["seat"] == seat
        }
        if (
            a["id"] not in group
            or len(group) < 2
            or seat == 0
            or any(
                t["seat"] == seat and t["zone"] == "hand" and t["surface"] == "face"
                for t in row["tiles"]
            )
        ):
            self.previous.clear()
            return
        _, _, size = shape(group[a["id"]])
        if size > 400 * (row["size"][0] / 1024) ** 2:
            return
        centre = np.rint(
            np.mean([np.rint(shape(t)[1]) for t in group.values()], axis=0)
        )
        boxes = scan(image, reader, centre)
        self.merge(row, group, boxes)

    def merge(self, row, group, boxes):
        anchor = self.anchor
        code = anchor["code"]
        self.previous = {
            k: v for k, v in self.previous.items() if 0 <= row["t_ms"] - v[0] <= 650
        }
        shapes = {i: shape(t) for i, t in group.items()}
        _, base, area = shapes[anchor["id"]]
        matches = {}
        # Refine an existing small observation only with consistent detections
        # at both crop scales and across nearby observations.
        for t in boxes:
            q, x, size = shape(t)
            if (
                t["code"] != code
                or not 0.48 * area < size < 1.8 * area
                or np.linalg.norm(x - base) > 3.3 * area**0.5
            ):
                continue
            near = [
                i
                for i, (v, y, s) in shapes.items()
                if np.linalg.norm(x - y) < 0.40 * min(s, size) ** 0.5
                and intersection(q, v) > 0.43 * max(s, size)
            ]
            if len(near) != 1:
                continue
            i = near[0]
            if group[i]["code"] not in (None, code):
                continue
            if i not in matches or np.linalg.norm(x - shapes[i][1]) < np.linalg.norm(
                shape(matches[i])[1] - shapes[i][1]
            ):
                matches[i] = t
        for i, t in matches.items():
            last = self.previous.get(i)
            self.previous[i] = (row["t_ms"],)
            if (
                last
                and row["t_ms"] - last[0] >= 80
                and not group[i]["code"]
                and group[i]["state"] in ("small", "uncertain")
            ):
                group[i].update(
                    code=code,
                    confidence=t["confidence"],
                    multi_frame=True,
                    zoom_read=True,
                    zoom_repeat=True,
                    quad=t["quad"],
                    zoom_box=True,
                )
        # A third face between two peaks must be independently detected, visible,
        # and separate from every other observation. Never infer a missing glyph.
        if anchor["id"] not in matches or len(group) != 2:
            return
        middle = []
        for i, j in combinations(matches, 2):
            if anchor["id"] not in (i, j):
                continue
            _left, x, s = shape(matches[i])
            _right, y, z = shape(matches[j])
            if not area**0.5 < np.linalg.norm(x - y) < 3.25 * area**0.5:
                continue
            for t in boxes:
                if t["code"] != code or t["confidence"] < 0.97:
                    continue
                q, p, size = shape(t)
                if (
                    not 0.65 * min(s, z) < size < 1.45 * max(s, z)
                    or np.linalg.norm(p - (x + y) * 0.5) > 0.20 * area**0.5
                ):
                    continue
                if any(
                    intersection(q, v) > 0.38 * min(size, b)
                    or np.linalg.norm(p - c) < 0.42 * min(size, b) ** 0.5
                    for v, c, b in (
                        shape(matches.get(u["id"], u)) for u in row["tiles"]
                    )
                ):
                    continue
                middle.append((t, i, j))
        if len(middle) != 1:
            return
        t, i, j = middle[0]
        slot = tuple(sorted((i, j)))
        for k in slot:
            group[k].update(quad=matches[k]["quad"], zoom_box=True)
        old = self.previous.get(slot)
        if not old:
            self.serial += 1
            marker, seen = 2000000000 + self.serial, 1
        else:
            _, marker, seen = old
            seen += 1
        self.previous[slot] = (row["t_ms"], marker, seen)
        row["tiles"].append(
            dict(
                t,
                id=marker,
                seen=seen,
                zone="meld",
                seat=anchor["seat"],
                zone_score=min(group[i]["zone_score"], group[j]["zone_score"]),
                seat_score=min(group[i]["seat_score"], group[j]["seat_score"]),
                surface="face",
                state="clear",
                border=False,
                inferred_link=False,
                status="new" if seen == 1 else "matched",
                zoom_read=True,
                between=list(slot),
                zoom_repeat=seen >= 2,
            )
        )
