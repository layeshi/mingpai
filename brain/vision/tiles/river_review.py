"""Final delivery checks for short camera pans, departing hand tracks and successive flips."""

from collections import Counter

import numpy as np
from action_memory import evidence, readable
from landings import centre
from river_map import RiverMap


def nearby(a, b, width):
    p, w = centre(a, width)
    q, h = centre(b, width)
    return bool(0.65 * min(w, h) < np.linalg.norm(p - q) < 2.8 * max(w, h))


def clean(t):
    return bool(
        readable(t)
        and t["zone"] == "river"
        and t["state"] == "clear"
        and not any(
            t.get(k)
            for k in ("border", "pending_landing", "inferred_link", "seat_pending")
        )
        and t["zone_score"] >= 0.92
        and t["seat_score"] >= 0.94
        and (t.get("confidence") or 0) >= 0.94
        and t.get("river_scores")
        and t["river_scores"][t["seat"]] >= 0.93
    )


class RiverReview:
    def __init__(self):
        self.map = RiverMap()
        self.history = {}
        self.last = None
        self.shown = {}
        self.held = {}
        self.outbound = {}
        self.hidden = {}
        self.seen = {}
        self.announced = set()
        self.withheld = {}
        self.waiting = None

    def _recover(self, row):
        now = row["t_ms"]
        if (
            not self.last
            or now - self.last["reported_ms"] < 3000
            or any(e["kind"] == "discard" for e in row["changes"])
            or row["reviews"]
        ):
            return
        backs = Counter(
            t["seat"]
            for t in row["tiles"]
            if t["zone"] == "hand" and t["surface"] == "back"
        )
        choices = []
        for t in row["tiles"]:
            i = t["id"]
            if i in self.announced or i in self.withheld or not clean(t):
                continue
            s = t["seat"]
            c = t["code"]
            prev = self.history.get(i)
            if not prev:
                continue
            first, at, number = prev
            if (
                not 100 <= now - at <= 450
                or not clean(first)
                or (first["seat"], first["code"]) != (s, c)
                or self.seen.get(i) != number
                or self.last["seat"] == s
            ):
                continue
            earlier = self.shown.get((s, c))
            proof = None
            if s == 0:
                old = self.outbound.get(c)
                if (
                    not old
                    or old["id"] == i
                    or first["seen"] != 1
                    or not 300 <= at - old["ms"] <= 1100
                    or old["id"] in self.announced
                    or earlier != old["id"]
                    or any(v["id"] == old["id"] and v["code"] for v in row["tiles"])
                ):
                    continue
                proof = {"basis": "hand_reappeared", "departure": old}
            elif backs[s] >= 3 and earlier == i:
                point, w = centre(first, row["size"][0])
                moved = float(np.linalg.norm(centre(t, row["size"][0])[0] - point))
                edge = min(
                    *point,
                    640 - point[0],
                    640 * row["size"][1] / row["size"][0] - point[1],
                )
                if first["seen"] == 1 and edge <= 1.5 * w and moved > 1.5 * w:
                    proof = {"basis": "pan_landing"}
                elif (
                    first["status"] == "recovered"
                    and i in self.hidden
                    and self.hidden[i]["seat"] == s
                    and 90 <= at - self.hidden[i]["ms"] <= 500
                    and moved > 0.65 * w
                ):
                    proof = {
                        "basis": "masked_landing",
                        "mask_frame": self.hidden[i]["frame"],
                    }
            if proof:
                choices.append(
                    dict(
                        id=i,
                        seat=s,
                        kind="discard",
                        code=c,
                        t_ms=now,
                        reported_ms=now,
                        support_frame=number,
                        **proof,
                    )
                )
        if len(choices) == 1:
            row["changes"].append(choices[0])

    def _flag(self, row, t, reason, prior):
        self.withheld[t["id"]] = (t["code"], row["t_ms"])
        row["reviews"].append(
            {
                "reason": reason,
                "frame": row["frame"],
                "seat": t["seat"],
                "code": t["code"],
                "id": t["id"],
                "prior": prior,
            }
        )

    def _flips(self, row):
        now = row["t_ms"]
        tiles = {t["id"]: t for t in row["tiles"]}
        width = row["size"][0]
        # An unsupported own landing can be followed immediately by a
        # neighbouring flip. Defer by one sample without backdating delivery.
        if self.waiting:
            old, proposal = self.waiting
            self.waiting = None
            first = tiles.get(old["id"])
            other = next(
                (
                    v
                    for v in tiles.values()
                    if v["id"] != old["id"]
                    and v["seen"] == 1
                    and v["seat"] == old["seat"]
                    and v["zone"] == "river"
                    and readable(v)
                    and first
                    and nearby(first, v, width)
                ),
                None,
            )
            if other and first["code"] == old["code"] and now - proposal["ms"] <= 450:
                self._flag(row, first, "paired_flips", proposal)
                self._flag(row, other, "paired_flips", proposal)
            elif (
                first
                and readable(first)
                and first["zone"] == "river"
                and first["code"] == old["code"]
                and first["seat"] == old["seat"]
                and now - proposal["ms"] <= 450
                and not any(e["kind"] == "discard" for e in row["changes"])
            ):
                row["changes"].append(
                    dict(
                        old,
                        reported_ms=now,
                        basis="source_rechecked",
                        proposal=proposal,
                    )
                )
            else:
                row["reviews"].append(
                    {
                        "reason": "lost_proposal",
                        "frame": row["frame"],
                        "id": old["id"],
                        "code": old["code"],
                        "seat": old["seat"],
                        "prior": proposal,
                    }
                )
        changes = []
        for e in row["changes"]:
            if e["kind"] != "discard":
                changes.append(e)
                continue
            i = e["id"]
            if i in self.withheld or i in self.announced:
                continue
            t = tiles[i]
            earlier = self.map.reappeared(e)
            if earlier:
                # The tile remains visible and public. Only the duplicate
                # action is withheld, not its current face.
                row["reviews"].append(
                    {
                        "reason": "same_spot",
                        "frame": row["frame"],
                        "id": i,
                        "seat": t["seat"],
                        "code": t["code"],
                        "prior": earlier,
                    }
                )
                continue
            neighbour = next(
                (
                    v
                    for v in tiles.values()
                    if v["id"] in self.withheld
                    and 0 <= now - self.withheld[v["id"]][1] <= 1000
                    and v["zone"] == "river"
                    and v["seat"] == e["seat"]
                    and v["code"] == self.withheld[v["id"]][0]
                    and nearby(t, v, width)
                ),
                None,
            )
            if neighbour:
                self._flag(row, t, "paired_flips", evidence(neighbour, row))
                continue
            if self.last:
                elapsed = now - self.last["reported_ms"]
                if (
                    self.last["seat"] == e["seat"]
                    and elapsed <= 2700
                    and e.get("basis") not in ("seat_review", "after_claim")
                    and not any(
                        v.get("previous") == "hand" and v["id"] == i
                        for v in row["changes"]
                    )
                ):
                    prev = tiles.get(self.last["id"])
                    suspect = next(
                        (
                            v
                            for v in tiles.values()
                            if v["id"] != i
                            and v["zone"] == "river"
                            and v["seat"] == t["seat"]
                            and not v["code"]
                            and nearby(t, v, width)
                        ),
                        None,
                    )
                    if (prev and elapsed <= 1200 and nearby(t, prev, width)) or suspect:
                        self._flag(row, t, "successive_flips", self.last)
                        continue
                if (
                    e["seat"] == 0
                    and e.get("basis") == "observed_vacancy"
                    and elapsed <= 2800
                    and not any(v["code"] == e["code"] for v in self.held.values())
                    and "superseded_id" not in e
                    and not self.waiting
                ):
                    self.waiting = (e, evidence(t, row))
                    t["pending_landing"] = True
                    continue
            changes.append(e)
        row["changes"] = changes
        for t in tiles.values():
            if (
                t["id"] in self.withheld
                and self.withheld[t["id"]][0] == t["code"]
                and t["zone"] == "river"
            ):
                t["event_uncertain"] = True

    def step(self, row):
        if row["reset"]:
            self.__init__()
        now = row["t_ms"]
        self.held = {i: v for i, v in self.held.items() if now - v["ms"] <= 3500}
        self.outbound = {
            k: v for k, v in self.outbound.items() if now - v["ms"] <= 1800
        }
        self.hidden = {i: v for i, v in self.hidden.items() if now - v["ms"] <= 1100}
        self.withheld = {i: v for i, v in self.withheld.items() if now - v[1] <= 20000}
        # Compare against positions as observed before classifying a
        # potential flip. The map cannot supply a missing face.
        self.map.record(row)
        self._flips(row)
        self._recover(row)
        for t in row["tiles"]:
            i = t["id"]
            if t["zone"] == "hand" and readable(t):
                self.held[i] = evidence(t, row)
            if t["zone"] != "river":
                continue
            if not t["code"] and t["state"] == "occluded":
                self.hidden[i] = evidence(t, row)
            if not readable(t):
                continue
            self.seen.setdefault(i, row["frame"])
            k = t["seat"], t["code"]
            if (
                not t["seat"]
                and i in self.held
                and self.held[i]["code"] == t["code"]
                and now - self.held[i]["ms"] <= 900
                and t.get("pending_landing")
            ):
                self.outbound[t["code"]] = dict(
                    evidence(t, row), held_frame=self.held[i]["frame"]
                )
            self.shown.setdefault(k, i)
        self.history = {
            t["id"]: (t.copy(), now, row["frame"])
            for t in row["tiles"]
            if t["zone"] == "river"
        }
        for e in row["changes"]:
            if e["kind"] == "discard":
                self.last = dict(e, frame=row["frame"])
                self.announced.add(e["id"])
