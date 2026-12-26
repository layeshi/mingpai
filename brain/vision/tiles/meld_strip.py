"""Rectify a foreshortened pair to search for a *detected* third face in between."""

from collections import defaultdict
from itertools import combinations

import cv2
import numpy as np
from features import CODES
from meld_focus import shape
from melds import public_face
from packs import pattern
from predict import intersection


def axes(q, step):
    a = (q[1] + q[2] - q[0] - q[3]) / 2
    b = (q[2] + q[3] - q[1] - q[0]) / 2
    cross = a[0] * b[1] - a[1] * b[0]
    if abs(cross) < 4:
        return None
    x, y = abs(np.linalg.solve(np.column_stack((a, b)), step))
    if y > x:
        x, y, b = y, x, a
    if not (0.57 <= x <= 1.35 and y < 0.24):
        return None
    return b, x


def strip(first, second):
    q, p, a = shape(first)
    v, r, b = shape(second)
    if min(a, b) < 90 or max(a, b) > 430 or min(a, b) < 0.52 * max(a, b):
        return None
    step = (r - p) / 2
    left, right = axes(q, step), axes(v, step)
    if left is None or right is None or left[1] + right[1] < 1.35:
        return None
    u, w = left[0], right[0]
    if u @ w < 0:
        w = -w
    height = (u + w) / 2
    det = step[0] * height[1] - step[1] * height[0]
    if abs(det) < 85:
        return None
    if det < 0:
        height = -height
    return step, height, (p + r) / 2


def detect(image, reader, probe, basis):
    step, height, centre = basis
    transform = np.column_stack((step / 25, height / 33))
    warp = np.column_stack((transform, centre - transform @ [68, 52]))
    crop = cv2.warpAffine(
        image, warp, (136, 104), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
    )
    quads = []
    for size in (136, 185):
        found = []
        for q, score, back, clear in reader._detect(crop, size):
            dx, dy = abs(q.mean(0) - [68, 52])
            if (
                dx > 6.5
                or dy > 8
                or score < 0.33
                or back > 0.18
                or clear < 0.66
                or not 420 < cv2.contourArea(q) < 1320
            ):
                continue
            found.append((float(score), np.float32(q @ transform.T + warp[:, 2])))
        if not found:
            continue
        strength, q = max(found, key=lambda pair: pair[0])
        if (q < 0).any() or (q >= image.shape[1::-1]).any():
            continue
        quads.append((strength, q))
    if not quads:
        return None
    # Position is supplied by an independent detector peak. Only use the
    # rectified midpoint for a second glyph read, never to fabricate a peak.
    centre_quad = np.float32(
        [
            centre + step * x + height * y
            for x, y in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))
        ]
    )
    scores = probe.predict(image, [q for _, q in quads] + [centre_quad])
    glyph = scores[-1]
    results = []
    for (strength, q), probs in zip(quads, scores[:-1], strict=True):
        k = int(probs.argmax())
        if k == len(CODES) or probs[k] < 0.86:
            continue
        if int(glyph.argmax()) != k and glyph.max() > 0.80:
            continue
        results.append((float(probs[k]), strength, k, q))
    if not results:
        return None
    confidence, strength, k, q = max(results, key=lambda row: row[0])
    return {
        "code": CODES[k],
        "confidence": round(confidence, 5),
        "score": round(strength, 5),
        "quad": q.astype(float).round(2).tolist(),
    }


class StripSearch:
    def __init__(self):
        self.slots = {}
        self.names = {}
        self.serial = 0

    def step(self, row, image, reader, probe, inventory):
        now = row["t_ms"]
        self.slots = {k: v for k, v in self.slots.items() if now - v[0] <= 850}
        self.names = {k: v for k, v in self.names.items() if now - v[0] <= 850}
        groups = defaultdict(list)
        revealed = {
            t["seat"]
            for t in row["tiles"]
            if t["zone"] == "hand" and t["surface"] == "face" and t["seat"] != 0
        }
        for t in row["tiles"]:
            seat = t["seat"]
            if t.get("between") and t.get("zoom_read") and t["code"]:
                key = (seat, *sorted(t["between"]))
                self.slots[key] = (now, t["code"], t["id"], now, t["seen"])
            if (
                not public_face(t)
                or seat in revealed
                or not seat
                or t["zone_score"] < 0.8
                or t["seat_score"] < 0.86
            ):
                continue
            if t["code"]:
                self.names[seat, t["id"]] = (now, t["code"])
            groups[seat].append(t)
        for seat, tiles in groups.items():
            if not 2 <= len(tiles) <= 10:
                continue
            locked = [p for p in inventory.packs if p.seat == seat]
            if (
                locked
                and seat not in inventory.new_call
                and len(tiles) <= sum(len(p.codes) for p in locked)
            ):
                continue
            for a, b in combinations(tiles, 2):
                code1 = self.names.get((seat, a["id"]), (0, None))[1]
                code2 = self.names.get((seat, b["id"]), (0, None))[1]
                if (
                    not code1
                    or not code2
                    or code1[0] != code2[0]
                    or abs(int(code1[1]) - int(code2[1])) > 2
                ):
                    continue
                basis = strip(a, b)
                if basis is None:
                    continue
                step, _, point = basis
                if any(
                    np.linalg.norm(shape(t)[1] - point) < 0.48 * np.linalg.norm(step)
                    for t in row["tiles"]
                ):
                    continue
                box = detect(image, reader, probe, basis)
                if not box or not pattern([code1, code2, box["code"]]):
                    continue
                q, _x, area = shape(box)
                if any(
                    intersection(q, v) > 0.38 * min(area, size)
                    for v, _, size in map(shape, row["tiles"])
                ):
                    continue
                key = (seat, *sorted([a["id"], b["id"]]))
                last = self.slots.get(key)
                if not last or last[1] != box["code"]:
                    self.serial += 1
                    idx = 4000000000 + self.serial
                    first = now
                    count = 1
                else:
                    _, _, idx, first, count = last
                    count += 1
                    if any(t["id"] == idx for t in row["tiles"]):
                        continue
                self.slots[key] = (now, box["code"], idx, first, count)
                repeat = count >= 2 and now - first >= 90
                tile = dict(
                    box,
                    id=idx,
                    seen=count,
                    zone="meld",
                    seat=seat,
                    zone_score=min(a["zone_score"], b["zone_score"]),
                    seat_score=min(a["seat_score"], b["seat_score"]),
                    surface="face",
                    state="clear",
                    border=False,
                    inferred_link=False,
                    status="matched" if count > 1 else "new",
                    between=list(key[1:]),
                    strip_read=True,
                    zoom_repeat=repeat,
                )
                row["tiles"].append(tile)
