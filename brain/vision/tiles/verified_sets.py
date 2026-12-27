"""Corroborate small exposed groups and departures with distinct visual witnesses."""

from collections import deque

from action_memory import readable
from landings import centre
from meld_focus import shape
from melds import public_face
from packs import alignment
from recovery_hand import continuous


def aligned(seq, limit=0.4):
    error = alignment(seq)
    return error is not None and error <= limit


def small(t, row):
    return t["state"] == "small" or shape(t)[2] * (1024 / row["size"][0]) ** 2 <= 320


class CalledSet:
    """Check three reads against the actual incoming face and a repeated row."""

    def __init__(self):
        self.pending = {}
        self.confirmed = {}
        self.warned = set()

    def observe(self, row, packs, calls, groups):
        now = row["t_ms"]
        faces = {
            t["id"]: t
            for t in row["tiles"]
            if t["seat"]
            and public_face(t)
            and t["zone_score"] >= 0.78
            and t["seat_score"] >= 0.85
            and t["state"] != "occluded"
            and not t.get("inferred_link")
        }
        used = {i for p in packs for i in p.ids}
        previous, self.pending = self.pending, {}
        for seat, call in calls.items():
            if (
                not seat
                or call.get("kind") != "river_to_meld"
                or now - call["ms"] > 6000
            ):
                continue
            code = call["code"]
            line = [t for i, t in faces.items() if t["seat"] == seat and i not in used]
            if (
                len(line) != 3
                or not aligned(line)
                or not any(small(t, row) for t in line)
            ):
                continue
            ids = frozenset(t["id"] for t in line)
            # The named readings are from their actual frames. A renumbered
            # end can confirm the line, but never supplies the missing name.
            key = seat, call["frame"]
            old = previous.get(key)
            if old:
                start, refs = old
                fixed = {v["id"] for v in refs}
                if (
                    90 <= now - start["ms"] <= 450
                    and len(fixed & ids) == 2
                    and not (fixed - ids) & {t["id"] for t in row["tiles"]}
                    and all(t["code"] in (None, code) for t in line if t["id"] in fixed)
                    and any(t["id"] in fixed and t["code"] == code for t in line)
                ):
                    yield (
                        (seat, (code,) * 3, refs, frozenset(fixed)),
                        {
                            "origin": call,
                            "arrivals": refs,
                            "first_frame": start["frame"],
                            "repeated": sorted(ids),
                        },
                    )
                    continue
            if call["id"] not in ids or not any(t.get("distant_read") for t in line):
                continue
            for who, codes, refs, tracks in groups:
                if (
                    who == seat
                    and codes == (code,) * 3
                    and tracks == ids
                    and all(v["ms"] >= call["ms"] and not v.get("move") for v in refs)
                    and sum(v["ms"] == now for v in refs) >= 2
                ):
                    self.pending[key] = ({"ms": now, "frame": row["frame"]}, refs)

    def contrary(self, row, group, packs):
        """A low-resolution re-read of the same row cannot silently rename a call."""
        seat, codes, _, ids = group
        if len(codes) != 3 or len(set(codes)) != 1:
            return None
        for p in packs:
            if (
                p.number in self.confirmed
                and p.seat == seat
                and len(p.codes) == 3
                and p.codes != codes
                and len(p.ids & ids) >= 2
                and any(t["id"] in ids and small(t, row) for t in row["tiles"])
            ):
                return p
        return None


def clear_face(t):
    return (
        t["surface"] == "face"
        and t["state"] == "clear"
        and t["code"]
        and not t.get("event_uncertain")
        and not t.get("region_conflict")
        and not t.get("border")
        and (t["confidence"] or 0) >= 0.95
    )


class HandSeparation:
    """An aligned fourth and the complete remaining hand are separate evidence."""

    def __init__(self):
        self.pictures = deque(maxlen=12)

    def observe(self, row):
        now = row["t_ms"]
        while self.pictures and now - self.pictures[0][0] > 1000:
            self.pictures.popleft()
        if any(e["kind"] == "discard" for e in row["changes"]):
            self.pictures.clear()
        self.pictures.append(
            (
                now,
                row["frame"],
                {
                    t["id"]: t
                    for t in row["tiles"]
                    if t["seat"] in (None, 0)
                    and t["zone"] in ("unknown", "hand", "meld")
                },
            )
        )

    def check(self, row, note, prior, own, packs):
        code = note["codes"][0]
        ids = set(note["ids"])
        base = 13 - 3 * sum(p.seat == 0 for p in packs)
        before = [v for v in prior if v["code"] != code]
        removed = [v for v in own if v["code"] == code]
        if (
            base < 4
            or len(prior) != base + 3
            or len(before) != base
            or not removed
            or not any(v["id"] in ids for v in prior if v["code"] == code)
            or {v["id"] for v in own if v["code"] != code} != {v["id"] for v in before}
        ):
            return None
        support = []
        rest = None
        for ms, frame, tiles in reversed(self.pictures):
            line = [t for t in tiles.values() if t["code"] == code and clear_face(t)]
            hand = [t for t in tiles.values() if t["zone"] == "hand" and t["seat"] == 0]
            if (
                len(line) != 4
                or not ids <= {t["id"] for t in line}
                or any(t["zone"] == "hand" for t in line)
                or not aligned(line, 0.28)
                or len(hand) not in (base, base - 1)
                or not continuous(hand)
                or not {t["id"] for t in hand} <= {v["id"] for v in before}
            ):
                if not support:
                    return None
                continue
            left = min(centre(t, 640)[0][0] for t in hand)
            right = max(centre(t, 640)[0][0] for t in line)
            if left - right <= 1.8 * max(centre(t, 640)[1] for t in line):
                return None
            if any(
                t["code"] not in (None, v["code"])
                for v in before
                if v["id"] in tiles
                for t in [tiles[v["id"]]]
            ):
                return None
            support.append({"frame": frame, "ids": sorted(t["id"] for t in line)})
            if len(hand) == base and all(clear_face(t) and readable(t) for t in hand):
                rest = {"frame": frame, "ids": sorted(t["id"] for t in hand)}
            if rest and len(support) >= 2 and row["t_ms"] - ms >= 90:
                return {
                    "pack": note["pack"],
                    "removed": removed,
                    "positions": support,
                    "hand": rest,
                }
        return None
