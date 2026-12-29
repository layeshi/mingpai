"""Conservative bridge between the physical hypotheses and the V18 public ledger.

A proposal is for review only. The original memory and the policy input are never
mutated. Use two overlapping pairs, not a count of tracker IDs, to distinguish
three equal tiles during a pan.
"""

from collections import Counter, defaultdict, deque
from itertools import combinations, pairwise
from math import dist, hypot
from statistics import median


def center(t):
    return tuple(sum(x) / 4 for x in zip(*t["quad"], strict=True))


def vector(a, b):
    x, y = center(a)
    u, v = center(b)
    return u - x, v - y


def length(v):
    return hypot(*v)


def span(t):
    q = t["quad"]
    return max(length((a[0] - b[0], a[1] - b[1])) for a, b in zip(q, q[1:] + q[:1]))


def adjacent(a, b):
    d = vector(a, b)
    size = (span(a) + span(b)) * 0.5
    return size > 0 and 0.6 * size < length(d) < 1.48 * size


def line_of_four(tiles):
    if len(tiles) != 4 or len({t["id"] for t in tiles}) != 4:
        return False
    a, b = max(combinations(tiles, 2), key=lambda p: length(vector(*p)))
    dx, dy = vector(a, b)
    total = hypot(dx, dy)
    if total < 1:
        return False
    if min(map(span, tiles)) <= 0:
        return False
    positions = []
    for t in tiles:
        x, y = vector(a, t)
        if abs(x * dy - y * dx) > 0.06 * total**2:
            return False
        positions.append((x * dx + y * dy) / total**2)
    positions.sort()
    return (
        all(0.26 < y - x < 0.41 for x, y in pairwise(positions))
        and 1.85 < total / median(map(span, tiles)) < 4.35
    )


def strong(t):
    return (
        t.get("surface") == "face"
        and t.get("code")
        and isinstance(t.get("id"), int)
        and not t.get("border")
        and not t.get("inferred_link")
        and not t.get("event_uncertain")
        and not t.get("seat_pending")
        and (t.get("confidence") or 0) >= 0.88
        and t["state"] in ("clear", "small")
        and len(t.get("quad", ())) == 4
    )


class GroupReview:
    def __init__(self):
        self.last = None
        self.throw = None
        self.pairs = deque()
        self.kongs = {}
        self.groups = {}
        self.warnings = {}

    def fourths(self, row, by_code):
        frame = row["frame"]
        now = row["t_ms"]
        current = {}
        for code, tiles in by_code.items():
            if not line_of_four(tiles):
                continue
            who = {
                t["seat"]
                for t in tiles
                if t["zone"] == "meld" and t["seat"] is not None
            }
            if len(who) != 1 or sum(t["zone"] == "meld" for t in tiles) < 2:
                continue
            seat = next(iter(who))
            if not all(
                t["zone"] == "unknown"
                or t["seat"] == seat
                and t["zone"] in ("hand", "meld")
                for t in tiles
            ):
                continue
            if any(
                len(p["codes"]) == 4 and p["seat"] == seat and code in p["codes"]
                for p in row["memory"]["packs"]
            ):
                continue
            key = seat, code, tuple(sorted(t["id"] for t in tiles))
            first, ts = self.kongs.get(key, (frame, now))
            current[key] = first, ts
            if now - ts >= 150 and (seat, code) not in self.warnings:
                self.warnings[seat, code] = {
                    "kind": "fourth",
                    "seat": seat,
                    "code": code,
                    "ids": list(key[2]),
                    "first": first,
                    "frame": frame,
                    "ms": now,
                }
        self.kongs = current

    def pair(self, seat, code, tiles, now, frame, snap):
        if len(tiles) != 2 or not adjacent(*tiles) or snap is None:
            return
        if not snap["plane"].get("valid") or snap["plane"].get("inlier_count", 0) < 3:
            return
        # A camera track can change mid-pan. Match the stable plane entity and
        # reject ID churn that lacks two spatially separate observations.
        eligible = {
            t["id"]: t
            for t in snap["items"]
            if t["seat"] == seat
            and t["code"] == code
            and t["zone"] == "meld"
            and t.get("support", 0) >= 0.8
            and t.get("code_prob", 0) >= 0.90
            and t.get("table_xy")
        }
        if not all(t["id"] in eligible for t in tiles):
            return
        a, b = [eligible[t["id"]] for t in tiles]
        ids = a["entity_id"], b["entity_id"]
        if ids[0] == ids[1] or dist(a["table_xy"], b["table_xy"]) < 1:
            return
        self.pairs.append(
            (seat, code, ids, [a["table_xy"], b["table_xy"]], frame, now, self.throw)
        )
        if (seat, code) in self.groups:
            return
        support = {t["entity_id"]: t for t in eligible.values()}
        if len(support) != 3:
            return
        for pivot in ids:
            sides = defaultdict(list)
            for s, c, p, coords, f, ts, play in self.pairs:
                if (
                    s != seat
                    or code != c
                    or not set(p) <= support.keys()
                    or pivot not in p
                ):
                    continue
                i = p.index(pivot)
                base, tip = coords[i], coords[1 - i]
                dx, dy = tip[0] - base[0], tip[1] - base[1]
                d = hypot(dx, dy)
                if (
                    dist(base, support[pivot]["table_xy"]) > 0.25 * d
                    or dist(tip, support[p[1 - i]]["table_xy"]) > 0.25 * d
                ):
                    continue
                sides[p[1 - i]].append((dx / d, dy / d, f, ts, play, d))
            if len(sides) != 2:
                continue
            first, last = sorted(sides.values(), key=lambda a: a[0][2])
            if any(
                len(side) < 2 or side[-1][3] - side[0][3] < 100
                for side in (first, last)
            ):
                continue
            if not all(
                x[0] * y[0] + x[1] * y[1] < -0.90 and 0.65 < x[5] / y[5] < 1.54
                for x in first
                for y in last
            ):
                continue
            play = first[0][4]
            if (
                not play
                or play["seat"] == seat
                or play["code"] != code
                or not 0 < first[0][3] - play["ms"] <= 4500
            ):
                continue
            if play["id"] in eligible or any(t["id"] < 0 for t in eligible.values()):
                continue
            self.groups[seat, code] = {
                "kind": "split_peng",
                "seat": seat,
                "code": code,
                "ids": sorted(eligible),
                "entities": sorted(support),
                "pivot": pivot,
                "source": play,
                "first": first[0][2],
                "first_ms": first[0][3],
                "frame": frame,
                "ms": now,
                "witnesses": [first[0][2], first[-1][2], last[0][2], last[-1][2]],
            }
            return

    def step(self, row, snap=None):
        now = row["t_ms"]
        frame = row["frame"]
        if (
            row.get("reset")
            or self.last
            and (row["segment"] != self.last[0] or not 0 <= now - self.last[1] <= 700)
        ):
            self.__init__()
        self.last = row["segment"], now
        if snap is not None:
            if (
                snap.get("offline")
                or snap["frame"] != frame
                or snap["segment"] != row["segment"]
                or snap["t_ms"] != now
            ):
                raise ValueError("复核应使用同帧的在线观测")
            if snap["plane"].get("reanchored") or snap.get("reset"):
                self.pairs.clear()
                self.groups.clear()
        if not row.get("duplicate"):
            for event in row["changes"]:
                if event["kind"] == "discard":
                    self.throw = {
                        "code": event["code"],
                        "seat": event["seat"],
                        "id": event["id"],
                        "frame": frame,
                        "ms": now,
                    }
            while self.pairs and now - self.pairs[0][5] > 6500:
                self.pairs.popleft()
            by_code = defaultdict(list)
            same = defaultdict(list)
            for tile in row["tiles"]:
                if tile.get("zone") == "hand" and tile.get("seat") != 0:
                    continue
                if not strong(tile):
                    continue
                by_code[tile["code"]].append(tile)
                if (
                    tile["zone"] == "meld"
                    and tile.get("seat") is not None
                    and (tile.get("seat_score") or 0) >= 0.9
                    and (tile.get("zone_score") or 0) >= 0.8
                ):
                    same[tile["seat"], tile["code"]].append(tile)
            self.fourths(row, by_code)
            for (s, c), tiles in same.items():
                self.pair(s, c, tiles, now, frame, snap)
        # No promotion of unassigned fourth tiles, unverified drops or extra copies.
        prior = row["memory"]["items"]
        self.groups = {
            k: g
            for k, g in self.groups.items()
            if now - g["ms"] <= 12000
            and not any(t["code"] == g["code"] and t["zone"] == "meld" for t in prior)
        }
        self.warnings = {
            k: g for k, g in self.warnings.items() if now - g["ms"] <= 12000
        }
        candidate = list(prior)
        proposals = []
        for key, g in self.groups.items():
            seat, code = key
            if key in self.warnings or any(
                t["zone"] == "meld" and t["code"] == code for t in prior
            ):
                continue
            if any(t["id"] in g["ids"] or t["id"] == g["source"]["id"] for t in prior):
                continue
            if Counter(t["code"] for t in candidate)[code] > 1:
                continue
            proposals.append(g)
            candidate.extend(
                {
                    "zone": "meld",
                    "seat": seat,
                    "id": i,
                    "code": code,
                    "frame": g["frame"],
                    "ms": g["ms"],
                    "pending": True,
                }
                for i in g["ids"]
            )
        warnings = [
            g
            for g in self.warnings.values()
            if not any(
                p["seat"] == g["seat"]
                and len(p["codes"]) == 4
                and g["code"] in p["codes"]
                for p in row["memory"]["packs"]
            )
        ]
        return {"items": candidate, "proposals": proposals, "warnings": warnings}
