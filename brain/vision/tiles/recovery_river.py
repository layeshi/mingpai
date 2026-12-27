"""Check a last throw against both positions when two copies touch."""

from collections import deque
from itertools import combinations

from action_memory import evidence, key, readable
from melds import public_face
from packs import alignment, pattern
from returning import distance
from river_map import project, view
from river_stay import strong


def named(t):
    return (
        t["zone"] == "river"
        and t["surface"] == "face"
        and t["code"]
        and not t.get("border")
        and not t.get("event_uncertain")
        and not t.get("region_conflict")
        and t["state"] == "clear"
        and t["zone_score"] >= 0.9
        and (t["confidence"] or 0) >= 0.95
    )


def direction(t):
    scores = t.get("river_scores")
    if scores and max(scores) >= 0.95:
        return scores.index(max(scores))
    return None


class Landings:
    def __init__(self):
        self.history = deque(maxlen=20)
        self.confirmed = {}
        self.pairs = {}
        self.kept = {}
        self.locked = {}
        self.last_play = None
        self.link = {}
        self.switched = {}

    def _overlap(self, row):
        # Once a camera turn separates two same-name tracks, the location
        # established by other table landmarks beats a brief seat wobble.
        now = row["t_ms"]
        self.kept = {i: v for i, v in self.kept.items() if now - v[0]["ms"] <= 12000}
        if not self.kept:
            return
        here = view(row)
        for t in row["tiles"]:
            i = t["id"]
            if i not in self.kept or not named(t) or i not in here.cells:
                continue
            old, ref = self.kept[i]
            if old["code"] != t["code"] or t.get("old_id") is not None:
                self.kept.pop(i)
                continue
            if t["seat"] == old["seat"]:
                if strong(t):
                    self.kept[i] = (evidence(t, row), here)
                continue
            match = project(ref, i, here, i)
            if not match:
                continue
            t["fixed_position"] = dict(origin=old, proposal=t["seat"], **match)
            t["seat"] = old["seat"]

    def _swap(self, row, first, other, here):
        # The old ID can move to the new tile. Require an independently
        # projected copy at the old position, not just another named face.
        seat = direction(first)
        if (
            not seat
            or not strong(other)
            or not other["seat"]
            or seat == other["seat"]
            or first["seat"] not in (None, seat)
        ):
            return None
        i, j = first["id"], other["id"]
        played = self.confirmed.get(i)
        if not played or key(played) != key(other) or j in self.confirmed:
            return None
        for prior, record in reversed(self.history):
            if row["t_ms"] - prior.ms > 2000:
                break
            if (
                i not in prior.cells
                or j in prior.cells
                or prior.cells[i][:2] != (other["code"], other["seat"])
            ):
                continue
            proof = project(prior, i, here, j)
            if proof and strong(record[i]):
                return dict(
                    origin=dict(played, frame=prior.frame, ms=prior.ms),
                    seat=seat,
                    **proof,
                )
        return None

    def _landing(self, row, a, b, proof, kind, plays):
        now = row["t_ms"]
        seat = proof["seat"]
        i, j = a["id"], b["id"]
        k = (i, j, a["code"], seat, kind)
        frames = self.pairs.setdefault(k, [])
        if frames and not 80 <= now - frames[-1]["ms"] <= 450:
            frames.clear()
        frames.append(dict(evidence(a, row), seat=seat))
        if len(frames) < 3 or k in self.locked:
            return
        if not self.last_play or self.last_play["ms"] > frames[0]["ms"] - 1200:
            return
        if plays and (
            len(plays) != 1
            or plays[0]["code"] != a["code"]
            or plays[0]["id"] not in (i, j)
        ):
            return
        if plays and plays[0]["id"] == i and plays[0]["seat"] == seat:
            return
        if a["seat"] is None:
            a.update(
                seat=seat, seat_score=a["river_scores"][seat], landing_direction=seat
            )
        if kind == "paired_landing":
            # Both real tracks are present. Restore the original ID to the
            # old position and give the other observed ID to the new throw.
            # Keep the permutation for later pictures, never edit history.
            if (
                i in self.switched
                or j in self.switched
                or any(
                    e["kind"] != "discard" and e["id"] in (i, j) for e in row["changes"]
                )
            ):
                return
            self.switched.update({i: j, j: i})
            a.update(id=j, position_id=i)
            b.update(id=i, position_id=j)
            i, j = j, i
            frames[-1] = evidence(a, row)
        entry = {
            "kind": "discard",
            "id": i,
            "seat": seat,
            "code": a["code"],
            "reported_ms": now,
            "t_ms": now,
            "basis": kind,
            "support": frames[:],
            "companion": evidence(b, row),
            "proof": proof,
        }
        if plays:
            entry["proposal"] = plays[0]
            row["changes"].remove(plays[0])
        row["changes"].append(entry)
        self.locked[k] = now
        if kind == "paired_landing":
            self.kept[j] = (evidence(b, row), view(row))
            self.confirmed[j] = evidence(b, row)
        row["reviews"].append(
            {"reason": kind, "frame": row["frame"], "id": i, "sibling": j}
        )

    def _hand_gap(self, row, a, b):
        i, j = a["id"], b["id"]
        if (
            not a["seat"]
            or key(a) != key(b)
            or i in self.confirmed
            or j not in self.confirmed
            or key(b) != key(self.confirmed[j])
            or not strong(b)
            or direction(a) != a["seat"]
        ):
            return None
        if a.get("link_reason") == "hand_gap" and a.get("inferred_link"):
            for ref, record in reversed(self.history):
                if row["t_ms"] - ref.ms > 1700:
                    break
                old = record.get(i)
                sibling = record.get(j)
                if (
                    old
                    and old["zone"] == "hand"
                    and old["surface"] == "back"
                    and old["seat"] == a["seat"]
                    and sibling
                    and strong(sibling)
                    and key(sibling) == key(b)
                ):
                    self.link[i] = {
                        "origin": {
                            "id": i,
                            "seat": a["seat"],
                            "frame": ref.frame,
                            "ms": ref.ms,
                        },
                        "seat": a["seat"],
                        "sibling": j,
                        "first": row["t_ms"],
                    }
                    break
        proof = self.link.get(i)
        if proof and proof["sibling"] == j and row["t_ms"] - proof["first"] <= 900:
            return proof
        return None

    def step(self, row):
        if self.switched:
            for t in row["tiles"]:
                if t["id"] in self.switched:
                    t.update(position_id=t["id"], id=self.switched[t["id"]])
                if t.get("old_id") in self.switched:
                    t["old_id"] = self.switched[t["old_id"]]
            row["changes"] = [
                dict(e, id=self.switched.get(e["id"], e["id"])) for e in row["changes"]
            ]
            row["reviews"] = [
                dict(e, id=self.switched[e["id"]])
                if e.get("id") in self.switched
                else e
                for e in row["reviews"]
            ]
        now = row["t_ms"]
        self.pairs = {
            k: v
            for k, v in self.pairs.items()
            if now - v[-1]["ms"] <= 450 and k not in self.locked
        }
        self.link = {k: v for k, v in self.link.items() if now - v["first"] <= 900}
        self._overlap(row)
        by_code = {}
        for t in row["tiles"]:
            if named(t):
                by_code.setdefault(t["code"], []).append(t)
        here = view(row)
        plays = [e for e in row["changes"] if e["kind"] == "discard"]
        for pair in by_code.values():
            if len(pair) != 2 or not 0.55 <= distance(*pair, row["size"][0]) <= 3.5:
                continue
            for a, b in (pair, pair[::-1]):
                proof = self._swap(row, a, b, here)
                kind = "paired_landing"
                if not proof:
                    proof = self._hand_gap(row, a, b)
                    kind = "same_seat_landing"
                if proof:
                    self._landing(row, a, b, proof, kind, plays)
                    break
            if any(
                e.get("basis") in ("paired_landing", "same_seat_landing")
                for e in row["changes"]
            ):
                break
        current = {t["id"]: t for t in row["tiles"]}
        for e in row["changes"]:
            if e["kind"] == "discard":
                self.last_play = self.confirmed[e["id"]] = dict(
                    evidence(current[e["id"]], row), seat=e["seat"], code=e["code"]
                )
        self.history.append((view(row) if self.switched else here, current))


class Chow:
    def __init__(self):
        self.backs = {}
        self.moved = {}

    def take(self, row, pending, items):
        now = row["t_ms"]
        self.backs = {k: v for k, v in self.backs.items() if now - v["ms"] <= 5500}
        self.moved = {k: v for k, v in self.moved.items() if now - v["ms"] <= 6000}
        for t in row["tiles"]:
            if t["zone"] == "hand" and t["seat"] and t["surface"] == "back":
                self.backs[t["id"]] = evidence(t, row)
        if not pending or pending.masked is None or pending.existing:
            return None
        src = pending.source
        i = src["id"]
        seat = (src["seat"] + 1) % 4
        if not seat or seat in pending.old_seats or set(pending.arrivals) - {seat}:
            return None
        if any(t["id"] == i and t["zone"] == "moving" for t in row["tiles"]):
            self.moved[i] = {"frame": row["frame"], "ms": now, "id": i}
        if (
            i not in self.moved
            or not src["ms"] < self.moved[i]["ms"] <= src["ms"] + 1800
        ):
            return None
        if any(
            t["zone"] == "river"
            and t["code"] == src["code"]
            and t["seat"] in (src["seat"], None)
            for t in row["tiles"]
        ):
            return None
        prior = pending.arrivals.get(seat, [])
        group = [
            t
            for t in row["tiles"]
            if t["seat"] == seat
            and public_face(t)
            and readable(t)
            and (t["confidence"] or 0) >= 0.95
            and t["zone_score"] >= 0.60
            and t["seat_score"] >= 0.9
        ]
        options = []
        for seq in combinations(group, 3):
            if pattern([t["code"] for t in seq]) != "chow" or alignment(seq) is None:
                continue
            held = [
                self.backs[t["id"]]
                for t in seq
                if t["code"] != src["code"] and t["id"] in self.backs
            ]
            incoming = [
                v
                for v in prior
                if v["frame"] < row["frame"]
                and any(t["id"] == v["id"] and t["code"] == src["code"] for t in seq)
            ]
            if (
                len(held) == 2
                and all(v["seat"] == seat and v["ms"] >= src["ms"] for v in held)
                and len(incoming) >= 2
            ):
                options.append(
                    {
                        "origin": src,
                        "seat": seat,
                        "masked": pending.masked,
                        "moving": self.moved[i],
                        "arrivals": [evidence(t, row) for t in seq],
                        "earlier": incoming,
                        "backs": held,
                    }
                )
        targets = [v for v in items if key(v) == key(src)]
        if len(options) == 1 and len(targets) == 1 and targets[0]["id"] == i:
            return dict(options[0], removed=targets[0])
        return None
