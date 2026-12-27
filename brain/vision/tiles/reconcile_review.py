"""Verify disputed events only from observations available at report time."""

from collections import deque
from itertools import combinations

import numpy as np
from action_memory import evidence, readable
from clear_spot import plane, vacant
from landing_review import LandingReview
from landings import centre
from melds import public_face
from packs import alignment, pattern


def recover_source(row, moves):
    """Restore the region of a named, directly witnessed, transferred tile."""
    if not moves:
        return
    tiles = {t["id"]: t for t in row["tiles"]}
    for seat, call in moves.items():
        t = tiles.get(call["id"])
        if (
            not t
            or t["zone"] != "unknown"
            or t.get("seat") is not None
            or t["surface"] != "face"
            or t["state"] != "clear"
            or t.get("border")
            or t["code"] != call["code"]
            or (t.get("confidence") or 0) < 0.95
            or row["t_ms"] - call["ms"] > 4200
            or t.get("event_uncertain")
            or t.get("region_conflict")
            or t.get("old_id") is not None
        ):
            continue
        nearby = [
            v
            for v in tiles.values()
            if public_face(v)
            and v["seat"] == seat
            and v["code"]
            and v["zone_score"] >= 0.85
            and v["seat_score"] >= 0.85
        ]
        pairs = [
            (a, b)
            for a, b in combinations(nearby, 2)
            if pattern([a["code"], b["code"], t["code"]])
            and alignment([a, b, t]) is not None
        ]
        if len(pairs) == 1:
            a, b = pairs[0]
            t.update(
                zone="meld",
                seat=seat,
                seat_score=min(a["seat_score"], b["seat_score"]),
                zone_score=min(a["zone_score"], b["zone_score"]),
                group_support={
                    "transfer_frame": call["frame"],
                    "ids": [a["id"], b["id"]],
                },
            )


def clean_face(t):
    return (
        readable(t)
        and t["zone"] == "river"
        and t["state"] == "clear"
        and not t.get("border")
        and not t.get("inferred_link")
        and t["zone_score"] >= 0.9
        and (t.get("confidence") or 0) >= 0.95
    )


class ReconcileReview(LandingReview):
    def __init__(self):
        super().__init__()
        self.call = None
        self.past = deque(maxlen=12)

    def remember(self, updates):
        for u in updates:
            if u["kind"] == "river_to_meld":
                self.call = u

    def _check_seat(self, row, t, event):
        call = self.call
        if (
            not call
            or not self.last
            or self.last["id"] != call["id"]
            or row["t_ms"] - call["ms"] > 6000
            or not clean_face(t)
            or event.get("basis")
            or t["seat_score"] > 0.80
            or not call["seat"]
            or t["seat"] == call["seat"]
        ):
            return
        seat = call["seat"]
        readings = [
            (f, prev["river_scores"][seat])
            for f, ms, tiles in self.past
            if row["t_ms"] - ms <= 950
            and (prev := tiles.get(t["id"]))
            and prev.get("river_scores")
            and prev["code"] == t["code"]
            and prev["zone"] == "river"
            and prev["river_scores"][seat] >= 0.60
        ]
        if len(readings) < 3 or max(v for _, v in readings) < 0.90:
            return
        event.update(
            basis="claim_seat",
            proposal_seat=t["seat"],
            seat=seat,
            t_ms=row["t_ms"],
            transfer_frame=call["frame"],
            vote_frames=[n for n, _ in readings],
        )
        t.update(
            seat=seat,
            seat_rechecked=True,
            seat_score=round(sum(x for _, x in readings) / len(readings), 4),
        )

    def _flips(self, row):
        super()._flips(row)
        tiles = {t["id"]: t for t in row["tiles"]}
        for e in list(row["changes"]):
            if e["kind"] != "discard":
                continue
            t = tiles[e["id"]]
            self._check_seat(row, t, e)
            if e.get("basis") != "short_landing" or t["seen"] > 6 or not clean_face(t):
                continue
            # Two freshly exposed, different glyphs in the same burst.
            # The second seat may still be ambiguous during the pan.
            p, w = centre(t, row["size"][0])
            for u in tiles.values():
                if (
                    u["id"] == t["id"]
                    or u["id"] in self.announced
                    or u["zone"] != "river"
                    or not u["code"]
                    or u["state"] != "clear"
                    or u["code"] == t["code"]
                    or not u.get("river_scores")
                    or u["river_scores"][e["seat"]] < 0.92
                    or u["seen"] > 4
                    or u.get("old_id") is not None
                    or u.get("border")
                ):
                    continue
                q, h = centre(u, row["size"][0])
                dist = np.linalg.norm(p - q) / max(w, h, 1)
                pair = (
                    dist < 1.8
                    and u["seat"] is None
                    and u["id"] in self.previous
                    and self.previous[u["id"]][0]["code"] == u["code"]
                )
                own = (
                    not e["seat"]
                    and u["seat"] == 0
                    and u["seen"] == 1
                    and u["id"] not in self.seen
                    and dist < 6
                    and abs(p[1] - q[1]) < 0.55 * w
                    and not any(v["code"] == t["code"] for v in self.held.values())
                )
                if not (pair or own):
                    continue
                row["changes"].remove(e)
                for first, second in ((t, u), (u, t)):
                    self._flag(row, first, "simultaneous_faces", evidence(second, row))
                    first["event_uncertain"] = True
                break

    def _recover(self, row):
        super()._recover(row)
        if (
            not self.last
            or row["reviews"]
            or len(self.past) < 3
            or any(e["kind"] == "discard" for e in row["changes"])
            or row["t_ms"] - self.last["reported_ms"] < 1800
        ):
            return
        now = row["t_ms"]
        candidates = []
        for t in row["tiles"]:
            i = t["id"]
            if (
                not clean_face(t)
                or not t["seat"]
                or t["seat_score"] < 0.72
                or i in self.announced
                or i in self.withheld
            ):
                continue
            recent = self.past[-1][2].get(i)
            if not recent:
                continue
            f, at, before = self.past[-2]
            first = before.get(i)
            if not first or now - at > 800 or now - at < 180:
                continue
            why = None
            if (
                recent["state"] == "uncertain"
                and recent["zone"] == "river"
                and recent["seat"] == t["seat"]
                and not recent["code"]
                and clean_face(first)
                and first["seat"] == t["seat"]
                and first["code"] == t["code"]
                and first.get("river_scores")
                and first["river_scores"][t["seat"]] > 0.8
                and self.seen.get(i) == f
            ):
                why = "interrupted_read"
            elif (
                first["zone"] == "moving"
                and first["code"] == t["code"]
                and first["seen"] <= 4
                and clean_face(recent)
                and recent["seat"] == t["seat"]
                and recent["code"] == t["code"]
                and t.get("pending_landing")
                and t.get("river_scores")
                and t["river_scores"][t["seat"]] >= 0.7
                and t["seat_score"] >= 0.80
                and not any(v["code"] == t["code"] for v in self.held.values())
                and any(
                    v["seat"] == t["seat"]
                    and v["id"] in self.announced
                    and v["code"] == t["code"]
                    and clean_face(v)
                    for v in row["tiles"]
                )
            ):
                why = "carried_copy"
                f, at, _ = self.past[-1]
            if why:
                earlier = next((q for q in self.spots.history if q.frame == f), None)
                if not earlier:
                    continue
                end = plane(row)
                proof = []
                for q in reversed(self.spots.history):
                    if (
                        250 <= at - q.ms <= 1750
                        and vacant(q, earlier, i)
                        and vacant(q, end, i)
                    ):
                        proof.append(q.frame)
                if len(proof) >= (1 if why == "interrupted_read" else 3):
                    candidates.append(
                        {
                            "kind": "discard",
                            "id": i,
                            "code": t["code"],
                            "seat": t["seat"],
                            "basis": why,
                            "support_frame": f,
                            "empty_frames": proof[:3],
                            "t_ms": now,
                            "reported_ms": now,
                        }
                    )
        if len(candidates) == 1:
            e = candidates[0]
            row["changes"].append(e)
            next(t for t in row["tiles"] if t["id"] == e["id"]).pop(
                "pending_landing", None
            )

    def step(self, row):
        super().step(row)
        self.past.append(
            (
                row["frame"],
                row["t_ms"],
                {
                    t["id"]: t.copy()
                    for t in row["tiles"]
                    if t["zone"] in ("river", "moving")
                },
            )
        )
