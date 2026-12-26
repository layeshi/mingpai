"""Separate single discards from groups of flips and candidates without a visible origin."""

from collections import Counter, deque

import cv2
import numpy as np


def centre(t, width):
    q = np.float32(t["quad"]) * (640 / width)
    return q.mean(axis=0), cv2.contourArea(q) ** 0.5


class Landings:
    def __init__(self):
        self.history = deque(maxlen=60)
        self.pending = {}
        self.blocked = {}
        self.last_report = {}
        self.previous = {}
        self.wall_clear = {}
        self.standing = set()
        self.opened = {}
        self.last_public = {}
        self.emitted = set()

    def _wall_vacated(self, t, width, height):
        # Compensate for head turns before checking that the same location
        # was seen behind a departing wall back. A lost old face disqualifies it.
        pt, scale = centre(t, width)
        wall = empty = 0
        for _, matrix, locations, kinds in reversed(self.history):
            try:
                old = np.linalg.solve(matrix, [*pt, 1.0])
            except np.linalg.LinAlgError:
                return False
            if abs(old[2]) < 1e-5:
                return False
            x, y = old[:2] / old[2]
            if min(x, y, 640 - x, height * 640 / width - y) < scale:
                break
            near = np.flatnonzero(
                np.linalg.norm(locations - [x, y], axis=1) < 0.72 * scale
            )
            if not len(near):
                if not wall:
                    empty += 1
            elif all(kinds[i] for i in near):
                wall += 1
            else:
                break
        return empty >= 1 and wall >= 2

    def _camera(self, raw):
        now = raw["t_ms"]
        while self.history and now - self.history[0][0] > 1550:
            self.history.popleft()
        if raw["motion"] is None:
            self.history.clear()
        for _, matrix, _, _ in self.history:
            matrix[:] = np.asarray(raw["motion"]) @ matrix

    def step(self, raw, row):
        now = row["t_ms"]
        self._camera(raw)
        tiles = {t["id"]: t for t in row["tiles"]}
        proposals = {e["id"]: e for e in row["changes"] if e["kind"] == "discard"}
        changes = [e for e in row["changes"] if e["kind"] != "discard"]
        self.last_report = {k: v for k, v in self.last_report.items() if now - v < 1800}
        self.last_public = {k: v for k, v in self.last_public.items() if now - v < 3500}
        self.wall_clear = {k: v for k, v in self.wall_clear.items() if now - v < 800}
        exposed = Counter(
            t["seat"]
            for t in tiles.values()
            if t["zone"] == "hand" and t["surface"] == "face" and t["seat"] in (1, 2, 3)
        )
        backs = Counter(
            t["seat"]
            for t in tiles.values()
            if t["zone"] == "hand" and t["surface"] == "back"
        )
        notes = []
        for s, n in exposed.items():
            if n >= 4 and backs[s] < 4:
                if s not in self.opened:
                    notes.append({"reason": "reveal", "seat": s, "count": n})
                self.opened[s] = now
        self.opened = {
            s: ms for s, ms in self.opened.items() if now - ms <= 20000 and backs[s] < 4
        }
        for i, t in tiles.items():
            seat = t["seat"]
            if t.get("event_uncertain"):
                self.blocked[i] = "ambiguous"
            if t["zone"] not in ("river", "meld"):
                continue
            if seat in self.opened and i not in self.standing:
                self.blocked[i] = "reveal"
            if (
                t["zone"] != "river"
                or not t["code"]
                or seat is None
                or i in self.blocked
            ):
                continue
            key = (seat, t["code"])
            if i not in self.emitted and i not in proposals and i not in self.pending:
                if (
                    t["seen"] == 1
                    and t["seat_score"] >= 0.85
                    and t["zone_score"] >= 0.85
                    and self._wall_vacated(t, *raw["size"])
                ):
                    self.wall_clear[i] = now
                if (
                    i in self.wall_clear
                    and self.previous.get(i) == key
                    and key not in self.last_public
                    and not t.get("region_conflict")
                    and backs[seat] >= 2
                ):
                    proposals[i] = {
                        "kind": "discard",
                        "seat": seat,
                        "code": t["code"],
                        "id": i,
                        "t_ms": now,
                        "basis": "vacated_wall",
                    }
            if self.previous.get(i) == key:
                self.last_public[key] = now
                self.standing.add(i)
        # Delay publication slightly, rather than retracting an event after
        # another tile in a group lands in the next camera frame.
        self.pending.update(proposals)
        by_seat = Counter(p["seat"] for p in self.pending.values())
        for s, n in by_seat.items():
            if n > 1:
                notes.append({"reason": "multiple", "seat": s, "count": n})
        for i, p in list(self.pending.items()):
            key = p["seat"], p["code"]
            age = now - p["t_ms"]
            if by_seat[p["seat"]] > 1:
                self.blocked[i] = "multiple"
            if (
                i in self.blocked
                or key in self.last_report
                or i in self.emitted
                or age > 1000
            ):
                self.pending.pop(i)
                continue
            t = tiles.get(i)
            if t is None or age < 160:
                continue
            if (t["zone"], t["seat"], t["code"]) != ("river", *key):
                continue
            self.pending.pop(i)
            self.last_report[key] = now
            self.emitted.add(i)
            changes.append(dict(p, reported_ms=now))
        self.previous = {}
        for i, t in tiles.items():
            if i in self.blocked and t["zone"] in ("river", "meld", "unknown"):
                t.update(
                    event_uncertain=True,
                    review_reason=self.blocked[i],
                    zone="unknown",
                    seat=None,
                    seat_score=None,
                    zone_score=None,
                )
                if self.blocked[i] == "reveal":
                    t.update(code=None, state="uncertain")
            elif i in self.pending:
                t["pending_landing"] = True
            elif t["zone"] == "river" and t["code"]:
                self.previous[i] = (t["seat"], t["code"])
            elif t["zone"] == "meld" and t["code"] and t["seen"] >= 3:
                self.standing.add(i)
        row["changes"] = [e for e in changes if e["id"] not in self.blocked]
        row["reviews"] = notes
        locations = np.float32([t["quad"] for t in tiles.values()]).reshape(
            -1, 4, 2
        ).mean(1) * (640 / raw["size"][0])
        kinds = [t["zone"] == "wall" and t["surface"] == "back" for t in tiles.values()]
        self.history.append((now, np.eye(3), locations, kinds))
