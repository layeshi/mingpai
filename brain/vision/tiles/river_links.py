"""Associate a departing public tile to an exposed slot without guessing unseen faces."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from landings import centre
from melds import public_face


@dataclass
class Origin:
    id: int
    code: str
    seat: int
    reported: float
    seen: float
    frame: int


class Links:
    def __init__(self):
        self.labels = {}
        self.next_id = 3000000000
        self.origin = None
        self.known = {}
        self.visible = {}
        self.previous = {}
        self.moving = {}

    def restore(self, row):
        for t in row["tiles"] + row["changes"]:
            t["id"] = self.labels.get(t["id"], t["id"])

    def _rename(self, row, src, dest, swap):
        # Track labels form a partial permutation. If a retired track returns
        # it receives a fresh number, never a second copy of the claimed tile.
        raw = {v: k for k, v in self.labels.items()}
        if swap:
            other = dest
        else:
            self.next_id += 1
            other = self.next_id
        self.labels[raw.get(dest, dest)] = src
        self.labels[raw.get(src, src)] = other
        for t in row["tiles"] + row["changes"]:
            if t["id"] == src:
                t["id"] = other
            elif t["id"] == dest:
                t["id"] = src

    def _match(self, t, row, trail):
        origin = self.origin
        if (
            t["seat"] == origin.seat
            or t["code"] != origin.code
            or t["zone_score"] < 0.85
            or t["seat_score"] < 0.9
            or (t.get("confidence") or 0) < 0.88
            or t.get("inferred_link")
        ):
            return False
        if (t["seat"], origin.code) in self.known:
            return False
        if t["id"] in self.visible and self.visible[t["id"]] <= origin.seen:
            return False
        clear = []
        moving = False
        for ms, prior, d in trail.nearby(t, row["size"][0]):
            if ms < origin.seen - 600:
                break
            if d < 0.50 and prior["zone"] == "meld" and prior["code"]:
                return False
            if d < 1.05 and prior["state"] == "carried" and ms > origin.seen:
                moving = True
            if d >= 0.66:
                clear.append(ms)
        return (
            len(clear) >= 3
            and clear[0] - clear[-1] >= 180
            and (moving or t["seen"] <= 3)
        )

    def _swap(self, current, options, row, trail, hints):
        origin = self.origin
        if (
            not public_face(current)
            or current["seat"] == origin.seat
            or current["code"]
        ):
            return None
        if current["zone_score"] < 0.85 or current["seat_score"] < 0.9:
            return None
        width = row["size"][0]
        occupants = Counter()
        named = set()
        for ms, old, d in trail.nearby(current, width):
            if (
                d < 0.45
                and old["id"] != origin.id
                and public_face(old)
                and old["seat"] == current["seat"]
            ):
                occupants[old["id"]] += 1
                if old["code"] and old["code"] != origin.code:
                    named.add(old["id"])
        existing = [k for k, n in occupants.items() if n >= 2 and k in named]
        if len(existing) != 1:
            return None
        # A close pair can exchange detector numbers after a grasp. Require
        # independent evidence of a new position, not just a familiar name.
        target = existing[0]
        other = next(
            (t for t in options if t["id"] == target and t["seat"] == current["seat"]),
            None,
        )
        if not other or other["code"] not in (None, origin.code):
            return None
        hint = hints.get(target)
        if not other["code"] and (not hint or hint[0] != origin.code or hint[1] < 0.55):
            return None
        if row["t_ms"] - self.moving.get(target, -1e6) > 850:
            return None
        a, r = centre(current, width)
        b, s = centre(other, width)
        if not 0.55 * min(r, s) < np.linalg.norm(a - b) < 1.8 * max(r, s):
            return None
        cleared = 0
        for ms, old, d in trail.nearby(other, width):
            if ms < origin.seen - 500:
                break
            if d < 0.50 and old["zone"] == "meld" and old["code"]:
                return None
            if d > 0.60:
                cleared += 1
        return other if cleared >= 2 else None

    def step(self, row, trail, hints):
        now = row["t_ms"]
        self.visible = {i: ms for i, ms in self.visible.items() if now - ms <= 3500}
        self.known = {k: ms for k, ms in self.known.items() if now - ms <= 30000}
        self.moving = {i: ms for i, ms in self.moving.items() if now - ms <= 1000}
        events = [e for e in row["changes"] if e["kind"] == "discard"]
        if events:
            e = events[-1]
            self.origin = (
                Origin(e["id"], e["code"], e["seat"], now, now, row["frame"])
                if len(events) == 1
                else None
            )
        if self.origin:
            self._associate(row, trail, hints)
        for t in row["tiles"]:
            if t["state"] == "carried":
                self.moving[t["id"]] = now
            if public_face(t):
                self.visible.setdefault(t["id"], now)
                if t["code"]:
                    self.known[t["seat"], t["code"]] = now
        self.previous = {t["id"]: t for t in row["tiles"] if public_face(t)}

    def _associate(self, row, trail, hints):
        now = row["t_ms"]
        src = self.origin
        current = next((t for t in row["tiles"] if t["id"] == src.id), None)
        if now - src.reported > 3000 or now - src.seen > 2100:
            self.origin = None
            return
        if (
            current
            and current["zone"] == "river"
            and current["seat"] == src.seat
            and current["code"] == src.code
        ):
            src.seen = now
            src.frame = row["frame"]
            return
        if now - src.seen < 300:
            return
        options = [t for t in row["tiles"] if public_face(t)]
        if not options:
            return
        if current:
            target = self._swap(current, options, row, trail, hints)
            if target is None:
                if src.id in self.previous and public_face(current):
                    self.origin = None
                return
        else:
            offers = [t for t in options if self._match(t, row, trail)]
            if len(offers) != 1:
                return
            target = offers[0]
        if any(
            t["id"] != target["id"]
            and t["code"] == src.code
            and t["zone"] == "meld"
            and t["seat"] == target["seat"]
            for t in options
        ):
            return
        if any(
            t["zone"] == "hand"
            and t["surface"] == "face"
            and t["seat"] == target["seat"]
            and target["seat"] != 0
            for t in row["tiles"]
        ):
            return
        old = target["id"]
        swap = current is not None
        self._rename(row, src.id, old, swap)
        target.update(
            link_reason="slot_swap" if swap else "river_gap",
            inferred_link=True,
            status="recovered",
            gap_ms=now - src.seen,
            old_id=old,
            origin_frame=src.frame,
            origin_seat=src.seat,
        )
        if swap:
            current.update(
                inferred_link=True, link_reason="restored_slot", old_id=src.id
            )
        row["changes"] = [
            e
            for e in row["changes"]
            if not (
                e["kind"] == "transfer"
                and (e["id"] == src.id or swap and e["id"] == old)
            )
        ]
        row["changes"].append(
            {
                "id": src.id,
                "kind": "transfer",
                "previous": "river",
                "zone": "meld",
                "seat": target["seat"],
                "code": target["code"],
                "t_ms": now,
            }
        )
        self.origin = None
