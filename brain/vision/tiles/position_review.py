"""Check seat proposals and simultaneous faces before rebuilding the V15C inventory."""

from collections import deque

from action_memory import evidence, key, readable
from landings import centre
from melds import public_face
from packs import alignment, pattern
from position_check import PositionInventory
from returning import distance
from river_stay import strong
from tracking import snapshot


class Check:
    def __init__(self):
        self.inventory = PositionInventory()
        self.renewed = {}
        self.cleared = {}
        self.bursts = {}
        self.sources = {}
        self.followup = None
        self.history = deque(maxlen=6)

    def _preserve(self, t, row):
        i = t["id"]
        prior = self.renewed.get(i)
        if t.get("renewed_read"):
            self.renewed[i] = evidence(t, row)
        elif prior and (
            row["t_ms"] - prior["ms"] > 4000
            or t.get("old_id") is not None
            or t["zone"] not in ("unknown", "river")
            or t["code"] not in (None, prior["code"])
        ):
            self.renewed.pop(i)
        elif (
            prior
            and t.get("event_uncertain")
            and t.get("review_reason") == "reveal"
            and not t["code"]
            and t.get("river_scores")
            and t["river_scores"][prior["seat"]] >= 0.95
        ):
            t["held_location"] = prior
            t["action_pending"] = t.pop("event_uncertain")
            t["region_conflict"] = True

    def _turn(self, row, e, t):
        if e["seat"] != 0 or len(self.history) < 3:
            return e
        path = [(f, tiles[t["id"]]) for f, tiles in self.history if t["id"] in tiles]
        reads = [
            (f, u)
            for f, u in path
            if u["zone"] == "river"
            and u["state"] == "clear"
            and u["code"] == e["code"]
            and u.get("river_scores")
        ]
        if len(reads) < 2 or not any(u["state"] == "carried" for _, u in path):
            return e
        a, b = reads[:2]
        scores = a[1]["river_scores"]
        seat = scores.index(max(scores))
        if (
            seat == 0
            or scores[seat] < 0.95
            or b[1]["river_scores"][seat] < 0.6
            or distance(a[1], t, row["size"][0]) < 3.5
        ):
            return e
        t.update(
            seat=seat,
            seat_score=min(scores[seat], b[1]["river_scores"][seat]),
            seat_rechecked=True,
        )
        return dict(
            e,
            seat=seat,
            basis="moving_seat",
            proposal_seat=0,
            vote_frames=[a[0], b[0]],
            t_ms=row["t_ms"],
        )

    def _reentry(self, row, current):
        # One existing river face and a fresh adjacent face may be marked
        # as a batch. The older location must predate the apparent cluster.
        now = row["t_ms"]
        self.cleared = {i: v for i, v in self.cleared.items() if now - v["ms"] <= 3500}
        self.bursts = {i: v for i, v in self.bursts.items() if now - v[0] < 5500}
        if (
            self.history
            and not self.followup
            and not any(e["kind"] == "discard" for e in row["changes"])
        ):
            f, prior = self.history[-1]
            candidates = []
            for i, t in current.items():
                first = prior.get(i)
                if (
                    not first
                    or first["seen"] != 1
                    or t["seen"] != 2
                    or not strong(first)
                    or t.get("review_reason") != "multiple"
                    or t["state"] != "clear"
                    or t["code"] != first["code"]
                    or not t.get("river_scores")
                    or t["river_scores"][first["seat"]] < 0.95
                    or t.get("border")
                    or t.get("region_conflict")
                    or t.get("old_id") is not None
                    or self.inventory.public.get(key(first))
                ):
                    continue
                for j, b in prior.items():
                    if (
                        i == j
                        or j not in current
                        or b["seen"] < 6
                        or not strong(b)
                        or b["seat"] != first["seat"]
                        or current[j].get("review_reason") != "multiple"
                        or distance(first, b, row["size"][0]) > 2.1
                    ):
                        continue
                    old = self.inventory.public.get(key(b), [])
                    if (
                        len(old) != 1
                        or now - old[0]["ms"] > 2200
                        or old[0]["id"] in current
                    ):
                        continue
                    candidates.append((t, first, old[0], b))
            if len(candidates) == 1:
                t, first, v, b = candidates[0]
                seat = first["seat"]
                i = t["id"]
                row["changes"].append(
                    {
                        "kind": "discard",
                        "id": i,
                        "code": t["code"],
                        "seat": seat,
                        "t_ms": now,
                        "reported_ms": now,
                        "basis": "returning_neighbour",
                        "origin": v,
                        "support_frame": f,
                        "sibling": b["id"],
                    }
                )
                self.cleared[i] = dict(evidence(t, row), zone="river", seat=seat)
        for i, t in current.items():
            if i in self.cleared:
                src = self.cleared[i]
                s = src["seat"]
                if (
                    t.get("review_reason") == "multiple"
                    and t.get("river_scores")
                    and t["river_scores"][s] >= 0.9
                    and t["code"] == src["code"]
                    and t["state"] == "clear"
                    and not t.get("border")
                ):
                    t.update(
                        zone="river",
                        seat=s,
                        zone_score=t["river_scores"][s],
                        seat_score=t["river_scores"][s],
                        paired_position=src,
                    )
                    t.pop("event_uncertain", None)
                    t.pop("review_reason", None)
                    self.cleared[i] = evidence(t, row)
                elif t.get("review_reason") in ("multiple", "reveal") and t.get(
                    "event_uncertain"
                ):
                    t["action_pending"] = t.pop("event_uncertain")
                    t["region_conflict"] = True
        for e in list(row["changes"]):
            if e["kind"] != "discard":
                continue
            t = current[e["id"]]
            if not strong(t) or t["seen"] > 8:
                continue
            path = [v[t["id"]] for _, v in self.history if t["id"] in v]
            if (
                len(path) < 4
                or not strong(path[0])
                or path[0]["seat"] == t["seat"]
                or path[0]["code"] != t["code"]
                or sum(u["zone"] == "moving" and u["code"] == t["code"] for u in path)
                < 2
            ):
                continue
            for other in row["tiles"]:
                if (
                    other["id"] == t["id"]
                    or not strong(other)
                    or other["seat"] != t["seat"]
                    or other["seen"] > 2
                    or distance(t, other, row["size"][0]) > 3.5
                ):
                    continue
                for a, b in ((t, other), (other, t)):
                    self.bursts[a["id"]] = (now, a["code"])
                    row["reviews"].append(
                        {
                            "reason": "simultaneous_faces",
                            "id": a["id"],
                            "code": a["code"],
                            "seat": a["seat"],
                            "frame": row["frame"],
                            "prior": evidence(b, row),
                        }
                    )
                break
        for i, (_, code) in self.bursts.items():
            t = current.get(i)
            if t and t["zone"] == "river" and t["code"] == code:
                t["event_uncertain"] = True
                row["changes"] = [
                    e for e in row["changes"] if e["kind"] != "discard" or e["id"] != i
                ]

    def _named(self, row):
        now = row["t_ms"]
        self.sources = {i: v for i, v in self.sources.items() if now - v["ms"] <= 6000}
        own = [
            t
            for t in row["tiles"]
            if public_face(t)
            and readable(t)
            and t["seat"] == 0
            and t["state"] == "clear"
            and t["zone_score"] >= 0.85
        ]
        for t in row["tiles"]:
            i = t["id"]
            if readable(t) and t["zone"] == "river" and t["seat"]:
                self.sources[i] = evidence(t, row)
                continue
            old = self.sources.get(i)
            if (
                not old
                or len(own) != 2
                or t["surface"] != "face"
                or t["zone"] != "unknown"
                or t["seat"] is not None
                or t["state"] != "clear"
                or t.get("border")
                or t.get("event_uncertain")
                or t.get("region_conflict")
                or t.get("old_id") is not None
                or old["code"] != t["code"]
                or (t.get("confidence") or 0) < 0.95
            ):
                continue
            if (
                not pattern([t["code"]] + [a["code"] for a in own])
                or alignment(own + [t]) is None
            ):
                continue
            t.update(
                zone="meld",
                seat=0,
                zone_score=min(a["zone_score"] for a in own),
                seat_score=min(a["seat_score"] for a in own),
                called_face={"origin": old, "peers": [a["id"] for a in own]},
            )

    def _companions(self, row, current):
        # Two named neighbours of a directly observed transfer may be
        # unassigned at the boundary of the wearer's standing row.
        for code, call in self.inventory.calls_seen.items():
            anchor = current.get(call["id"])
            if (
                not anchor
                or not public_face(anchor)
                or anchor["seat"] != 0
                or anchor["code"] != code
                or anchor["zone_score"] < 0.9
                or not 0 < row["t_ms"] - call["ms"] <= 5200
            ):
                continue
            others = [
                t
                for t in row["tiles"]
                if t["id"] != anchor["id"]
                and t["state"] == "clear"
                and t["code"] == code
                and t["surface"] == "face"
                and t["zone"] in ("unknown", "meld")
                and t["seat"] in (0, None)
                and (t["confidence"] or 0) >= 0.95
                and not t.get("border")
                and not t.get("region_conflict")
                and not t.get("event_uncertain")
                and t.get("old_id") is None
            ]
            if len(others) != 2 or alignment(others + [anchor]) is None:
                continue
            w = row["size"][0]
            if any(centre(t, w)[0][0] <= centre(anchor, w)[0][0] for t in others):
                continue
            for t in others:
                if t["zone"] == "unknown":
                    t.update(
                        zone="meld",
                        seat=0,
                        zone_score=anchor["zone_score"],
                        seat_score=anchor["seat_score"],
                        called_peers={
                            "transfer_frame": call["frame"],
                            "anchor": call["id"],
                            "peers": [u["id"] for u in others],
                        },
                    )

    def _split_hand(self, row):
        visible = [t for t in row["tiles"] if t["zone"] == "hand" and t["seat"] == 0]
        packs = [p for p in self.inventory.packs if p.seat == 0]
        if not packs or len(visible) not in (16 - 3 * len(packs), 17 - 3 * len(packs)):
            return
        w = row["size"][0]
        visible.sort(key=lambda t: centre(t, w)[0][0])
        a, b = visible[:3], visible[3:]
        if not b or any(
            not readable(t) or t["state"] != "clear" or t.get("border") for t in a
        ):
            return
        matching = [
            p
            for p in packs
            if pattern(p.codes) == "pung" and tuple(t["code"] for t in a) == p.codes
        ]
        if (
            len(matching) != 1
            or any(t["id"] in matching[0].ids for t in row["tiles"])
            or alignment(a) is None
            or min(t["zone_score"] for t in a) > 0.75
        ):
            return
        r, scale = centre(a[-1], w)
        l, unit = centre(b[0], w)
        if l[0] - r[0] <= 2.1 * max(scale, unit):
            return
        for t in a:
            t.update(
                zone="unknown",
                seat=None,
                region_conflict=True,
                prior_pack=matching[0].number,
            )

    def _possible_pair(self, row, current):
        # A second uncertain landing next to a fresh one merits a brief
        # hold. Publish on the later clock only when no pair forms.
        plays = [e for e in row["changes"] if e["kind"] == "discard"]
        if self.followup:
            e, peer, frame = self.followup
            self.followup = None
            t = current.get(e["id"])
            other = current.get(peer)
            if (
                not plays
                and t
                and strong(t)
                and t["code"] == e["code"]
                and t["seat"] == e["seat"]
                and row["t_ms"] - e["reported_ms"] <= 450
            ):
                if (
                    other
                    and strong(other)
                    and other["seat"] == t["seat"]
                    and distance(other, t, row["size"][0]) <= 3
                ):
                    for a, b in ((t, other), (other, t)):
                        self.bursts[a["id"]] = (row["t_ms"], a["code"])
                        row["reviews"].append(
                            {
                                "reason": "simultaneous_faces",
                                "id": a["id"],
                                "code": a["code"],
                                "seat": a["seat"],
                                "frame": row["frame"],
                                "prior": evidence(b, row),
                            }
                        )
                else:
                    row["changes"].append(
                        dict(
                            e,
                            t_ms=row["t_ms"],
                            reported_ms=row["t_ms"],
                            basis="pair_checked",
                            proposal_frame=frame,
                        )
                    )
        if len(plays) != 1 or plays[0].get("basis") != "short_landing":
            return
        e = plays[0]
        t = current[e["id"]]
        if not strong(t):
            return
        nearby = [
            u
            for u in current.values()
            if u["zone"] == "river"
            and u["seat"] == t["seat"]
            and u["seen"] == 1
            and u["state"] == "uncertain"
            and not u["code"]
            and u["zone_score"] >= 0.9
            and u["seat_score"] >= 0.9
            and distance(t, u, row["size"][0]) < 2.5
        ]
        if len(nearby) == 1:
            row["changes"].remove(e)
            self.followup = (e, nearby[0]["id"], row["frame"])
            t.update(pending_landing=True, event_uncertain=True)
            row["reviews"].append({"reason": "cluster", "count": 2, "id": t["id"]})

    def step(self, source):
        if source["reset"]:
            self.__init__()
        row = dict(
            source,
            tiles=[t.copy() for t in source["tiles"]],
            changes=list(source["changes"]),
            reviews=list(source["reviews"]),
        )
        current = {t["id"]: t for t in row["tiles"]}
        for t in row["tiles"]:
            self._preserve(t, row)
        for n, e in enumerate(row["changes"]):
            if e["kind"] == "discard":
                row["changes"][n] = self._turn(row, e, current[e["id"]])
        self._possible_pair(row, current)
        self._reentry(row, current)
        self._named(row)
        self._companions(row, current)
        self._split_hand(row)
        self.history.append((row["frame"], current))
        row["groups"] = snapshot(row["tiles"])
        row["memory"] = self.inventory.step(row)
        return row
