"""Recheck the wearer's continuous row using only observed faces and spacing."""

import itertools
from collections import Counter
from math import dist
from statistics import median

from action_memory import HAND_MS, key
from landings import centre
from opening import difference, possible_exchange


def continuous(tiles):
    points = [centre(t, 640) for t in tiles]
    points.sort(key=lambda v: v[0][0])
    first, last = points[0][0], points[-1][0]
    length = dist(first, last)
    if length < 1:
        return False
    step = length / (len(points) - 1)
    gaps = [dist(a[0], b[0]) for a, b in itertools.pairwise(points)]
    if not (
        0.58 * median(p[1] for p in points)
        <= step
        <= 1.35 * median(p[1] for p in points)
        and min(gaps) > 0.72 * step
        and max(gaps) < 1.33 * step
    ):
        return False
    dx, dy = (last - first) / length
    return dx > 0.77 and all(
        abs((p[0] - first[0]) * dy - (p[1] - first[1]) * dx) < 0.19 * step
        for p, _ in points
    )


class HandRow:
    def __init__(self):
        self.previous = None

    def step(self, row, inventory):
        prior = self.previous
        self.previous = None
        if inventory.meld_count or any(p.seat == 0 for p in inventory.packs):
            return
        # Positions cannot fill in a missing name. All faces, including
        # the disputed edge, are read again in the incoming picture.
        seq = [
            t
            for t in row["tiles"]
            if t["seat"] in (None, 0)
            and t["zone"] in ("hand", "unknown", "meld")
            and t["surface"] == "face"
            and t["code"]
            and not t.get("border")
            and not t.get("event_uncertain")
            and (not t.get("region_conflict") or t["seat"] == 0 and t["zone"] == "hand")
            and t["state"] == "clear"
            and (t["confidence"] or 0) >= 0.95
        ]
        if len(seq) == 13 and (
            not inventory.opening.started or any(t.get("region_conflict") for t in seq)
        ):
            return
        if len(seq) not in (13, 14) or not continuous(seq):
            return
        seq.sort(key=lambda t: centre(t, 640)[0][0])
        disputed = [
            i
            for i, t in enumerate(seq)
            if t["zone"] != "hand" or t["seat"] != 0 or t.get("region_conflict")
        ]
        if disputed and (
            len(disputed) > 4 or max(disputed) >= 4 and min(disputed) < len(seq) - 4
        ):
            return
        names = tuple(t["code"] for t in seq)
        self.previous = (row["frame"], row["t_ms"], names)
        if (
            not disputed
            or not prior
            or prior[2] != names
            or not 80 <= row["t_ms"] - prior[1] <= 450
        ):
            return
        for i in disputed:
            t = seq[i]
            t["row_evidence"] = {
                "first_frame": prior[0],
                "zone": t["zone"],
                "region_conflict": bool(t.get("region_conflict")),
                "seat": t["seat"],
                "peers": [u["id"] for u in seq],
            }
            t.update(
                zone="hand",
                region_conflict=False,
                seat=0,
                seat_score=t.get("seat_score") or 0.0,
                zone_score=t.get("zone_score") or 0.0,
            )
        row["reviews"].append(
            {
                "reason": "continuous_hand",
                "frame": row["frame"],
                "first_frame": prior[0],
                "ids": [seq[i]["id"] for i in disputed],
            }
        )


def missing_edge(inv, prior, when, own, public, row):
    """One slot missing immediately after a separately observed claim."""
    if (
        inv.last_separate is None
        or when is None
        or row["t_ms"] - when > HAND_MS
        or row["t_ms"] - inv.last_separate > 450
        or inv.last_separate - when < 500
        or inv.hand_time != row["t_ms"]
        or inv.opening.waiting is not None
        or len(prior) != len(own) + 1
        or len(own) != 13 - 3 * inv.meld_count
        or any(e["seat"] == 0 for e in row["changes"])
        or any(t["id"] in {u["id"] for u in public} for t in prior)
    ):
        return None
    old = Counter(key(v) for v in prior)
    new = Counter(key(v) for v in own)
    if not new <= old:
        return None
    delta = old - new
    missing = [
        v for v in prior if delta[key(v)] and v["id"] not in {u["id"] for u in own}
    ]
    if len(missing) != 1 or any(
        t["id"] == missing[0]["id"] and t["zone"] in ("river", "moving", "meld")
        for t in row["tiles"]
    ):
        return None
    return missing[0]


def exchange(inv, row, entries, confirmed, public):
    # Legal change alone proves nothing. Require both a previously known
    # row and thirteen new clear faces, with at least eight continuous IDs.
    if (
        public
        or inv.opening.started
        or any(t["kind"] == "discard" for t in row["changes"])
    ):
        return None
    prior = inv.opening.waiting or inv.hand
    if len(prior) != 13:
        return None
    held = [v for v in entries if v["zone"] == "hand"]
    if len(held) != 13 or sum(v["id"] in confirmed for v in held) < 8:
        return None
    removed, added = difference(prior, held)
    if not possible_exchange(removed, added):
        return None
    faces = [t for t in row["tiles"] if t["zone"] == "hand" and t["seat"] == 0]
    if (
        len(faces) != 13
        or not continuous(faces)
        or not all(
            t["state"] == "clear"
            and not t.get("border")
            and t["seat_score"] >= 0.95
            and t["zone_score"] >= 0.85
            and not t.get("inferred_link")
            and (t["confidence"] or 0) >= 0.98
            for t in faces
        )
    ):
        return None
    return {
        "removed": list(removed),
        "added": list(added),
        "prior": list(prior),
        "arrivals": held,
    }
