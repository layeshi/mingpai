"""Distinguish a changing opening hand from a brief head turn."""

from collections import Counter, deque


def difference(before, after):
    old = Counter(t["code"] for t in before)
    new = Counter(t["code"] for t in after)
    return tuple(sorted((old - new).elements())), tuple(sorted((new - old).elements()))


def possible_exchange(removed, added):
    return all(len(v) == 3 and len({x[0] for x in v}) == 1 for v in (removed, added))


class Opening:
    def __init__(self):
        self.started = False
        self.waiting = None
        self.last_whole = {}
        self.motion = deque(maxlen=48)
        self.disturbed = None

    def step(self, row, held, known, public):
        now = row["t_ms"]
        if self.started:
            return None
        if public or any(e["kind"] == "discard" for e in row["changes"]):
            self.started = True
            self.waiting = None
            return None
        backs = Counter(
            t["seat"]
            for t in row["tiles"]
            if t["zone"] == "hand" and t["surface"] == "back" and t["seat"] in (1, 2, 3)
        )
        for s, n in backs.items():
            if n >= 12:
                self.last_whole[s] = now
        moving = sum(t["zone"] == "moving" for t in row["tiles"])
        self.motion.append((now, moving))
        if self.waiting is None:
            # Multiple previously established rows shrink while the wearer's
            # own row becomes unreadable. A single occlusion is not a swap.
            changed = sum(
                0 < n <= 11 and now - self.last_whole.get(s, -1e5) < 3500
                for s, n in backs.items()
            )
            active = any(n >= 3 and now - time <= 1600 for time, n in self.motion)
            if len(known) != 13 or len(held) > 3 or changed < 2 or not active:
                self.disturbed = None
            elif self.disturbed is None:
                self.disturbed = now
            elif now - self.disturbed >= 600:
                self.waiting = list(known)
                return {"kind": "hand_unsettled", "frame": row["frame"], "ms": now}
            return None
        if len(held) != 13:
            return None
        removed, added = difference(self.waiting, held)
        visible = [t for t in row["tiles"] if t["zone"] == "hand" and t["seat"] == 0]
        if (
            len(visible) == 13
            and possible_exchange(removed, added)
            and max(Counter(t["code"] for t in held).values()) <= 4
            and all(
                t["state"] == "clear"
                and not t.get("border")
                and t["seat_score"] >= 0.95
                and t["zone_score"] >= 0.93
                and (t.get("confidence") or 0) >= 0.98
                for t in visible
            )
        ):
            self.waiting = None
            return {
                "kind": "hand_replaced",
                "frame": row["frame"],
                "ms": now,
                "removed": list(removed),
                "added": list(added),
            }
        return None
