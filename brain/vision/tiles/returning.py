"""Cross-check a fresh landing with the visible rows immediately before it."""

from collections import Counter, deque

import numpy as np
from action_memory import evidence, key, readable
from landings import centre
from river_stay import strong


def distance(a, b, w):
    p, r = centre(a, w)
    q, s = centre(b, w)
    return float(np.linalg.norm(p - q) / max(r, s, 1))


class Recent:
    def __init__(self):
        self.window = deque(maxlen=48)
        self.stopped = {}

    def save(self, row):
        now = row["t_ms"]
        self.stopped = {i: k for i, k in self.stopped.items() if now - k[0] < 5500}
        while self.window and now - self.window[0][1] > 8500:
            self.window.popleft()
        tiles = {
            t["id"]: t
            for t in row["tiles"]
            if t["surface"] == "face" and t["zone"] in ("moving", "river")
        }
        counts = Counter(key(t) for t in tiles.values() if strong(t))
        self.window.append((row["frame"], now, tiles, counts))

    def _companion(self, row, t):
        if len(self.window) < 2 or t["seen"] > 4:
            return None
        first = self.window[-2][2].get(t["id"])
        mid = self.window[-1][2].get(t["id"])
        if (
            not first
            or not mid
            or not strong(first)
            or first["code"] != t["code"]
            or mid["zone"] != "moving"
        ):
            return None
        for other in row["tiles"]:
            if (
                other["id"] == t["id"]
                or not strong(other)
                or other["seat"] != t["seat"]
                or other["seen"] > 4
                or distance(t, other, row["size"][0]) > 3.5
            ):
                continue
            before = self.window[-2][2].get(other["id"])
            if (
                before
                and before["state"] == "occluded"
                and before["seen"] == first["seen"]
            ):
                return other
        return None

    def increase(self, row, seen, public):
        # A new track and a previously reported copy appear together twice.
        # Require a real increase over both the stored and recent counts.
        if len(self.window) < 4:
            return None
        choices = []
        now = row["t_ms"]
        for t in row["tiles"]:
            if (
                t["seat"] != 0
                or t["seen"] != 2
                or not strong(t)
                or t.get("pending_landing")
                or t.get("renewed_read")
                or t["id"] in seen
                or t.get("old_id") is not None
            ):
                continue
            pos = key(t)
            existing = public.get(pos, [])
            if (
                len(existing) != 1
                or existing[0]["id"] not in seen
                or existing[0]["id"] == t["id"]
            ):
                continue
            same = next(
                (
                    a
                    for a in row["tiles"]
                    if a["id"] == existing[0]["id"] and key(a) == pos and readable(a)
                ),
                None,
            )
            if (
                not same
                or same["state"] != "clear"
                or same.get("border")
                or not same.get("river_scores")
                or same["river_scores"][0] < 0.95
                or same["zone_score"] < 0.88
            ):
                continue
            before = [counts[pos] for _, ms, _, counts in self.window if now - ms > 800]
            if not before or max(before) != 1 or sum(before) < 3:
                continue
            joint = [
                f
                for f, ms, tiles, counts in self.window
                if 90 <= now - ms <= 700
                and counts[pos] == 2
                and all(
                    a["id"] in tiles
                    and key(tiles[a["id"]]) == pos
                    and strong(tiles[a["id"]])
                    for a in (t, same)
                )
            ]
            if len(joint) != 1:
                continue
            if sum(1 for a in row["tiles"] if strong(a) and a["seen"] <= 2) > 1:
                continue
            choices.append(
                {
                    "kind": "discard",
                    "seat": 0,
                    "code": t["code"],
                    "id": t["id"],
                    "basis": "count_increase",
                    "support_frame": joint[0],
                    "existing": existing[0],
                    "t_ms": now,
                    "reported_ms": now,
                }
            )
        return choices[0] if len(choices) == 1 else None

    def check(self, row, last):
        for e in list(row["changes"]):
            if e["kind"] != "discard":
                continue
            t = next(v for v in row["tiles"] if v["id"] == e["id"])
            other = self._companion(row, t)
            if other:
                row["changes"].remove(e)
                for a, b in ((t, other), (other, t)):
                    self.stopped[a["id"]] = (row["t_ms"], a["code"])
                    row["reviews"].append(
                        {
                            "reason": "simultaneous_faces",
                            "frame": row["frame"],
                            "id": a["id"],
                            "seat": a["seat"],
                            "code": a["code"],
                            "prior": evidence(b, row),
                        }
                    )
                continue
            if (
                e.get("basis") != "short_landing"
                or not last
                or last.get("basis") != "count_increase"
            ):
                continue
            # During the same pan, two old faces can get new IDs. They are
            # distinct from a second newly seen copy at another position.
            if (
                0 < row["t_ms"] - last["reported_ms"] < 850
                and e["seat"] == last["seat"]
                and strong(t)
                and last["code"] != t["code"]
                and sum(strong(u) and key(u) == key(t) for u in row["tiles"]) == 2
            ):
                prior = [
                    f
                    for f, ms, _, counts in self.window
                    if row["t_ms"] - ms > 1300 and counts[key(t)] == 2
                ]
                if len(prior) >= 2:
                    row["changes"].remove(e)
                    row["reviews"].append(
                        {
                            "reason": "old_pair",
                            "id": t["id"],
                            "seat": t["seat"],
                            "code": t["code"],
                            "frame": row["frame"],
                            "prior_frames": prior[-2:],
                            "play_frame": last["frame"],
                        }
                    )
        for t in row["tiles"]:
            if (
                t["id"] in self.stopped
                and t["zone"] == "river"
                and t["code"] == self.stopped[t["id"]][1]
            ):
                t["event_uncertain"] = True
                row["changes"] = [
                    e
                    for e in row["changes"]
                    if e["kind"] != "discard" or e["id"] != t["id"]
                ]

    def landing(self, row, t, first, held):
        if not self.window or first["seen"] != 1 or t["seen"] != 2:
            return None
        w = row["size"][0]
        if t["seat"] == 0:
            p, width = centre(first, w)
            if (
                len(held) >= 2
                and len({v["frame"] for v in held}) == 1
                and p[1] + 2.1 * width >= 640 * row["size"][1] / w
                and distance(t, first, w) > 2.2
                and all(v["ms"] >= row["t_ms"] - 2300 for v in held)
            ):
                return {"basis": "hand_pan", "held": held}
        elif len(self.window) >= 3:
            for i, v in self.window[-2][2].items():
                old = self.window[-3][2].get(i)
                if (
                    not old
                    or old["state"] != "occluded"
                    or v["seen"] > 3
                    or not readable(v)
                    or v["code"] == t["code"]
                    or v["zone"] != "river"
                    or distance(v, first, w) > 0.48
                    or not v.get("river_scores")
                    or v["river_scores"][t["seat"]] < 0.94
                    or i in self.window[-1][2]
                ):
                    continue
                return {
                    "basis": "changed_read",
                    "prior_id": i,
                    "prior_frame": self.window[-2][0],
                }
        return None
