"""Associate a single observed hand vacancy with a new river tile; never name a back."""

from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Slot:
    seat: int
    position: np.ndarray
    size: float
    last: float
    seen: int
    supported: int = 0
    first: float = 0
    recent: float = 0


class Handoff:
    def __init__(self):
        self.slots = {}
        self.labels = {}
        self.serial = 0
        self.known = set()
        self.wall = {}
        self.hands = {}
        self.last_draw = -10000
        self.play_started = False
        self.hand_sizes = {}
        self.visible_counts = {}

    def _update(self, row, transform):
        ms = row["t_ms"]
        backs = [
            t
            for t in row["tiles"]
            if t["zone"] == "hand" and t["seat"] in (1, 2, 3) and t["surface"] == "back"
        ]
        quads = (
            np.float32([t["quad"] for t in backs]).reshape(-1, 4, 2)
            * 640
            / row["size"][0]
        )
        centres = quads.mean(1)
        by_seat = {s: centres[[t["seat"] == s for t in backs]] for s in (1, 2, 3)}
        if transform is None:
            self.slots.clear()
        seen = {t["id"] for t in row["tiles"]}
        for k in list(self.slots):
            s = self.slots[k]
            if ms - s.last > 1650 or k in seen:
                del self.slots[k]
                continue
            old = s.position
            p = np.asarray(transform) @ [*old, 1]
            if abs(p[2]) < 1e-6:
                del self.slots[k]
                continue
            s.position = p[:2] / p[2]
            diff = by_seat[s.seat] - s.position
            if len(diff) < 2:
                continue
            dist = np.linalg.norm(diff, axis=1) / s.size
            i, j = np.argsort(dist)[:2]
            # Require two distinct neighbours, one on each side of the projected
            # missing tile. Reject whole-row occlusion or an already filled slot.
            if (
                0.62 < dist[i] <= 1.35
                and dist[j] <= 1.52
                and dist[i] > 0.60 * dist[j]
                and np.dot(diff[i], diff[j])
                < -0.84 * s.size * s.size * dist[i] * dist[j]
            ):
                if not s.supported or ms - s.recent > 420:
                    s.first = ms
                    s.supported = 0
                s.recent = ms
                s.supported += 1
        for t, q, p in zip(backs, quads, centres, strict=True):
            if (
                cv2.contourArea(q) > 0
                and t["seen"] >= 2
                and t["state"] not in ("truncated", "carried")
            ):
                self.slots[t["id"]] = Slot(
                    t["seat"], p, cv2.contourArea(q) ** 0.5, ms, t["seen"]
                )

    def _join(self, t, k, s, now, reason):
        self.labels[t["id"]] = self.labels.get(k, k)
        # Any reappearance of the retired source is a fresh observation.
        self.serial += 1
        self.labels[k] = 1000000000 + self.serial
        t.update(
            link_reason=reason,
            inferred_link=True,
            status="recovered",
            gap_ms=now - s.last,
        )

    def _draw(self, row, transform):
        ms = row["t_ms"]
        tiles = row["tiles"]
        if transform is None:
            self.wall.clear()
            self.hands.clear()
        seen = {t["id"] for t in tiles}
        backs = [t for t in tiles if t["zone"] == "wall" and t["surface"] == "back"]
        q = (
            np.float32([t["quad"] for t in backs]).reshape(-1, 4, 2)
            * 640
            / row["size"][0]
        )
        points = q.mean(1)
        for k, s in list(self.wall.items()):
            if k in seen or ms - s.last > 1900:
                del self.wall[k]
                continue
            v = np.asarray(transform) @ [*s.position, 1]
            if abs(v[2]) < 1e-5:
                del self.wall[k]
                continue
            s.position = v[:2] / v[2]
            if not len(points):
                continue
            x, y = s.position
            if (
                min(x, y, 640 - x, 640 * row["size"][1] / row["size"][0] - y)
                < s.size * 0.7
            ):
                continue
            dist = np.linalg.norm(points - s.position, axis=1).min() / s.size
            if dist < 0.45:
                del self.wall[k]
            elif 0.60 < dist < 1.6:
                if not s.supported:
                    s.first = ms
                s.supported += 1
                s.recent = ms
        for t, a, p in zip(backs, q, points, strict=True):
            if (
                cv2.contourArea(a) > 0
                and t["seen"] >= 3
                and t["state"] == "clear"
                and t["zone_score"] > 0.90
            ):
                self.wall[t["id"]] = Slot(
                    -1, p, cv2.contourArea(a) ** 0.5, ms, t["seen"]
                )
        # A whole packet or a returning row does not establish a one-to-one draw.
        hands = [t for t in tiles if t["zone"] == "hand" and t["seat"] is not None]
        arrivals = [
            t
            for t in hands
            if t["id"] not in self.hands
            and t["seen"] <= 3
            and not t.get("inferred_link")
            and (t["seat"] == 0) == (t["surface"] == "face")
        ]
        counts = Counter(t["seat"] for t in hands)
        # Exclude dealing and head turns. A draw is an isolated gain on an
        # established row, not simply the first appearance of a tile.
        if any(
            t["zone"] == "river"
            and t["code"]
            and t["seen"] >= 3
            and not t.get("event_uncertain")
            for t in tiles
        ):
            self.play_started = True
        offers = [
            k
            for k, s in self.wall.items()
            if 950 <= ms - s.last <= 1800
            and s.supported >= 2
            and s.recent - s.first >= 90
            and ms - s.recent <= 1100
        ]
        if (
            self.play_started
            and len(offers) == 1
            and len(arrivals) == 1
            and ms - self.last_draw > 1200
        ):
            t = arrivals[0]
            seat = t["seat"]
            same = [v for v in hands if v["seat"] == seat and v["id"] in self.hands]
            increased = (
                counts[seat] in (8, 11, 14)
                and self.visible_counts.get(seat) == counts[seat] - 1
            )
            named = (
                seat == 0
                and t["code"]
                and t["state"] == "clear"
                and not t.get("border")
            )
            if (
                self.wall[offers[0]].seen >= 6
                and len(same) >= 6
                and t["seat_score"] >= 0.90
                and t["zone_score"] >= 0.85
                and (increased or named)
                and 0 <= ms - self.hand_sizes.get(seat, -1e6) < 1800
            ):
                src = offers[0]
                self._join(t, src, self.wall.pop(src), ms, "wall_gap")
                self.last_draw = ms
        for seat, n in counts.items():
            if n in (7, 10, 13) and self.visible_counts.get(seat) == n:
                self.hand_sizes[seat] = ms
        self.visible_counts = counts
        self.hands = {k: v for k, v in self.hands.items() if ms - v < 2000}
        self.hands.update({t["id"]: ms for t in hands})

    def step(self, row, transform):
        self._update(row, transform)
        self._draw(row, transform)
        now = row["t_ms"]
        arrivals = [
            t
            for t in row["tiles"]
            if t["zone"] == "river"
            and t["seat"] in (1, 2, 3)
            and t["surface"] == "face"
            and not t.get("event_uncertain")
            and t["seen"] <= 3
            and t["id"] not in self.known
            and not t.get("inferred_link")
        ]
        count = Counter(t["seat"] for t in arrivals)
        for t in arrivals:
            seat = t["seat"]
            if count[seat] != 1 or t["seat_score"] < 0.80:
                continue
            offers = [
                k
                for k, s in self.slots.items()
                if s.seat == seat
                and 450 <= now - s.last <= 1500
                and s.supported >= 2
                and s.recent - s.first >= 100
                and now - s.recent <= 750
                and s.seen >= 3
            ]
            if len(offers) != 1:
                continue
            k = offers[0]
            s = self.slots.pop(k)
            self._join(t, k, s, now, "hand_gap")
        for t in row["tiles"]:
            k = t["id"]
            if t["zone"] in ("river", "meld") and not t.get("event_uncertain"):
                self.known.add(k)
            t["id"] = self.labels.get(k, k)
        for change in row["changes"]:
            change["id"] = self.labels.get(change["id"], change["id"])
