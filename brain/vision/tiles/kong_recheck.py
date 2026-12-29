"""Post-score visual experiment for double occupancy in a confirmed kong.

Operate on sequential observations only. This is not in the frozen V21 runtime.
Never alter raw detections, a concealed hand, a river or a confirmed pack.
"""

from collections import Counter
from itertools import combinations
from math import dist
from occupancy_review import _readable_opponent_meld, _quad_overlap, _valid_quad


def groups(memory):
    result = {}
    for p in memory.get("packs", ()):
        codes, ids = p["codes"], frozenset(p["ids"])
        if (
            p["kind"] != "kong"
            or p.get("disputed")
            or p["seat"] not in (1, 2, 3)
            or len(ids) != 4
            or len(codes) != 4
            or len(set(codes)) != 1
            or not codes[0]
        ):
            continue
        linked = [v for v in memory["items"] if v.get("pack") == p["pack"]]
        if (
            len(linked) != 4
            or {v["id"] for v in linked} != ids
            or any(
                (v["seat"], v["code"], v["zone"]) != (p["seat"], codes[0], "meld")
                for v in linked
            )
        ):
            continue
        result[(p["pack"], p["seat"], codes[0], p.get("first_frame"))] = ids
    return result


def stamp(t):
    return tuple(t.get(k) for k in ("seat", "code", "id", "zone", "frame", "ms"))


def same_slot(row, previous, current, extra):
    """A track dropped out of a confirmed row and a new track replaced it.
    The three other tracks constrain pitch and both endpoints independently."""
    old = extra["id"]
    fixed = current & previous
    if (
        len(fixed) != 3
        or old not in previous - current
        or extra["frame"] != row["frame"]
        or extra["ms"] != row["t_ms"]
    ):
        return None
    (new,) = current - previous
    tracks = [t for t in row["tiles"] if t["id"] in current | previous]
    if len(tracks) != 5:
        return None
    faces = {t["id"]: t for t in tracks}
    if len(faces) != 5 or any(
        not _readable_opponent_meld(t)
        or t["seat"] != extra["seat"]
        or t["code"] != extra["code"]
        or t.get("inferred_link")
        or t.get("seat_pending")
        or (t.get("seat_score") or 0) < 0.9
        or (t.get("zone_score") or 0) < 0.85
        or (t.get("confidence") or 0) < 0.85
        or not _valid_quad(t.get("quad"))
        for t in faces.values()
    ):
        return None
    if min(faces[i]["confidence"] for i in (old, new)) < 0.95:
        return None
    _, coverage = _quad_overlap(faces[old]["quad"], faces[new]["quad"])
    if coverage < 0.35:
        return None
    centers = {
        i: tuple(sum(p[k] for p in t["quad"]) / 4 for k in (0, 1))
        for i, t in faces.items()
    }
    a, b = max(
        combinations(sorted(fixed), 2),
        key=lambda ij: dist(centers[ij[0]], centers[ij[1]]),
    )
    x, y = centers[a]
    dx, dy = centers[b][0] - x, centers[b][1] - y
    pitch = dist(centers[a], centers[b]) / 3
    if pitch < 3 or dist(centers[old], centers[new]) > 2 * pitch / 3:
        return None
    slots = {}
    for i, (u, v) in centers.items():
        offset = (dx * (u - x) + dy * (v - y)) / (3 * pitch * pitch)
        across = abs(dy * (u - x) - dx * (v - y)) / (3 * pitch * pitch)
        if abs(offset - round(offset)) > 0.4 or across > 0.25:
            return None
        slots[i] = round(offset)
    if (
        {slots[i] for i in current} != {0, 1, 2, 3}
        or slots[old] != slots[new]
        or slots[old] not in (1, 2)
    ):
        return None
    return dict(
        basis="overlapping_tracks",
        witness=row["frame"],
        replacement=new,
        slot=slots[old],
        overlap=round(coverage, 4),
    )


class KongRecheck:
    def __init__(self):
        self.last = None
        self.before = {}
        self.retired = {}

    def step(self, row):
        frame, ms, segment = row["frame"], row["t_ms"], row.get("segment")
        if (
            row.get("reset")
            or not self.last
            or segment != self.last[0]
            or frame != self.last[1] + 1
            or not 0 < ms - self.last[2] <= 700
        ):
            self.before.clear()
            self.retired.clear()
        self.last = (segment, frame, ms)
        if row.get("duplicate"):
            self.before.clear()
            return row
        mem = row["memory"]
        previous, self.before = self.before, groups(mem)
        if not self.before:
            self.retired.clear()
            return row
        visible = {t["id"] for t in row["tiles"]}
        index = {t["id"]: t for t in mem["items"]}
        if len(index) != len(mem["items"]):
            self.retired.clear()
            return row
        # An explicit reacquisition can remove a prior observation for one
        # frame while the older tracker emits that identical record again.
        # Remember the exact retired observation, never just its name or ID.
        for key, (obs, when) in list(self.retired.items()):
            tid = obs[2]
            if (
                key not in self.before
                or tid in visible
                or tid in index
                and (stamp(index[tid]) != obs or index[tid].get("pack") is not None)
            ):
                del self.retired[key]
        removed = []
        for key, ids in self.before.items():
            if key not in previous:
                continue
            pack, seat, code, _ = key
            before = previous[key]
            for event in mem.get("updates", ()):
                if (
                    event.get("kind") != "pack_reacquired"
                    or event.get("pack") != pack
                    or event.get("seat") != seat
                    or event.get("frame") != frame
                    or event.get("ms") != ms
                    or set(event.get("ids", ())) != ids
                    or len(ids - before) < 2
                ):
                    continue
                old = event["removed"]
                if (
                    old["id"] in before - ids
                    and old["id"] not in visible | index.keys()
                    and (old["seat"], old["code"], old["zone"]) == (seat, code, "meld")
                    and old["frame"] < frame
                    and old["ms"] < ms
                ):
                    self.retired[key] = (stamp(old), frame)

            if not mem["conflict"]:
                continue
            unbound = [
                t for t in mem["items"] if t["code"] == code and t["id"] not in ids
            ]
            if len(unbound) != 1:
                continue
            extra = unbound[0]
            if (
                extra["seat"] != seat
                or extra["zone"] != "meld"
                or extra.get("pack") is not None
            ):
                continue
            proof = same_slot(row, before, ids, extra)
            if (
                not proof
                and key in self.retired
                and self.retired[key][0] == stamp(extra)
            ):
                proof = dict(basis="reacquired", witness=self.retired[key][1])
            if proof:
                removed.append(
                    dict(
                        proof,
                        id=extra["id"],
                        frame=extra["frame"],
                        code=code,
                        seat=seat,
                        pack=pack,
                    )
                )
        if not removed:
            return row
        discard = {e["id"] for e in removed}
        items = [t for t in mem["items"] if t["id"] not in discard]
        conflict = any(n > 4 for n in Counter(t["code"] for t in items).values())
        turn = dict(mem["turn"])
        # Occupancy evidence alone cannot vouch for a ready hand.
        if not conflict and turn["state"] == "conflict":
            turn["state"] = "stale"
            turn.pop("frame", None)
            turn.pop("ms", None)
        return dict(
            row,
            memory=dict(
                mem,
                items=items,
                conflict=conflict,
                stale=sum(t["ms"] < ms for t in items),
                turn=turn,
            ),
            kongReview=dict(removed=removed),
        )
