"""Reacquire an occupied slot, or announce a distinct observed landing, never both."""

from collections import deque

from action_memory import evidence, key, readable
from landings import centre
from recovery_river import direction
from returning import distance
from river_map import project, view
from river_stay import strong


def clear(t):
    return (
        t["surface"] == "face"
        and t["state"] == "clear"
        and t["code"]
        and (t["confidence"] or 0) >= 0.95
        and not t.get("region_conflict")
        and not t.get("inferred_link")
        and not t.get("border")
        and t.get("old_id") is None
    )


class Returns:
    """A prior throw is located by independent river markers, never by count."""

    def __init__(self):
        self.positions = {}
        self.previous = {}
        self.active = {}

    def step(self, row, inventory):
        now = row["t_ms"]
        self.positions = {
            k: loc for k, loc in self.positions.items() if now - loc[0]["ms"] <= 30000
        }
        plays = [e for e in row["changes"] if e["kind"] == "discard"]
        for e in plays:
            loc = view(row)
            i = e["id"]
            if i in loc.cells and loc.cells[i][:2] == (e["code"], e["seat"]):
                t = next(u for u in row["tiles"] if u["id"] == i)
                self.positions[i] = evidence(t, row), loc
        old, self.previous = self.previous, {}
        self.active = {i: v for i, v in self.active.items() if now - v["ms"] <= 2000}
        for t in row["tiles"]:
            i = t["id"]
            seat = direction(t)
            if (
                i in self.active
                and t.get("event_uncertain")
                and t.get("review_reason") == "unconfirmed_source"
                and t["zone"] == "unknown"
                and t.get("old_id") is None
                and t["code"] in (None, self.active[i]["code"])
                and seat in (None, self.active[i]["seat"])
                and (seat is None or not clear(t))
            ):
                # A weak follow-up neither refreshes nor invalidates the last
                # measured position. Keep the old observation timestamp.
                t["action_pending"] = t.pop("event_uncertain")
                t["region_conflict"] = True
                continue
            if (
                t.get("review_reason") != "unconfirmed_source"
                or not t.get("event_uncertain")
                or seat is None
                or not clear(t)
                or t["zone"] != "unknown"
            ):
                if readable(t) or t.get("old_id") is not None:
                    self.active.pop(i, None)
                continue
            k = ("river", seat, t["code"])
            other = inventory.public.get(k, [])
            if len(other) != 1 or any(
                u["id"] != i and readable(u) and key(u) == k for u in row["tiles"]
            ):
                continue
            current = other[0]["id"]
            if current == i and i in self.active and key(self.active[i]) == k:
                proof = self.active[i]["proof"]
            elif (
                current in self.positions
                and current != i
                and inventory.uncertain_move == current
            ):
                origin, ref = self.positions[current]
                if (
                    key(origin) != k
                    or i in ref.visible
                    or any(x["id"] == current and x["code"] for x in row["tiles"])
                ):
                    continue
                here = view(row)
                here.cells[i] = (t["code"], seat, *centre(t, row["size"][0]))
                match = project(ref, current, here, i)
                if not match or match["distance"] > 0.24:
                    continue
                prior = old.get((current, i))
                hit = {"ms": now, "frame": row["frame"], **match}
                self.previous[current, i] = hit
                if not prior or not 90 <= now - prior["ms"] <= 450:
                    continue
                proof = {"origin": origin, "matches": [prior, hit]}
            else:
                continue
            t.update(
                zone="river",
                seat=seat,
                zone_score=t["river_scores"][seat],
                seat_score=t["river_scores"][seat],
                renewed_river=proof,
            )
            t.pop("event_uncertain")
            t["prior_review"] = t.pop("review_reason")
            self.active[i] = dict(evidence(t, row), proof=proof)


class BriefLanding:
    """Two matching seat reads following an actually observed arrival."""

    def __init__(self):
        self.history = deque(maxlen=5)
        self.early = {}
        self.announced = set()
        self.last = None

    def _candidate(self, row, t, inventory):
        seat = direction(t)
        i = t["id"]
        now = row["t_ms"]
        if (
            not seat
            or i in self.announced
            or t.get("seat_pending") != "seat_unseen"
            or t.get("seen", 0) not in (3, 4, 5)
            or not clear(t)
            or t.get("event_uncertain")
            or t["zone"] != "river"
            or t["zone_score"] < 0.85
            or inventory.public.get(("river", seat, t["code"]))
            or not any(
                r.get("id") == i
                and r.get("seat") == seat
                and r["reason"] == "seat_unseen"
                for r in row["reviews"]
            )
        ):
            return None
        path = [(f, ms, tiles[i]) for f, ms, tiles in self.history if i in tiles]
        if not path:
            return None
        first, start, initial = path[0]
        f, ms, before = path[-1]
        if (
            initial["seen"] != 1
            or initial["state"] not in ("carried", "occluded")
            or now - start > 950
            or not 90 <= now - ms <= 450
            or before["zone"] != "river"
            or not clear(before)
            or before["code"] != t["code"]
            or before.get("event_uncertain")
            or before["seat"] != seat
            or direction(before) != seat
            or before["zone_score"] < 0.85
            or any(u["code"] not in (None, t["code"]) for _, _, u in path)
            or any(u["id"] != i and u.get("seat_pending") for u in row["tiles"])
        ):
            return None
        return {
            "kind": "discard",
            "id": i,
            "code": t["code"],
            "seat": seat,
            "basis": "visible_landing",
            "arrival_frame": first,
            "vote_frames": [f, row["frame"]],
            "t_ms": now,
            "reported_ms": now,
        }

    def step(self, row, inventory):
        now = row["t_ms"]
        self.early = {
            k: v for k, v in self.early.items() if now - v["reported_ms"] <= 2500
        }
        kept = []
        for e in row["changes"]:
            if e["kind"] == "discard":
                prior = self.early.get(e["id"])
                if prior and (prior["seat"], prior["code"]) == (e["seat"], e["code"]):
                    row["reviews"].append(
                        {
                            "id": e["id"],
                            "reason": "already_reported",
                            "prior": prior,
                            "proposal": e,
                        }
                    )
                    continue
                if e.get("basis") == "crossing_landing":
                    self.early[e["id"]] = e
                self.last = now
                self.announced.add(e["id"])
            kept.append(e)
        row["changes"] = kept
        if self.last is not None and now - self.last >= 1400:
            votes = [
                (t, e)
                for t in row["tiles"]
                if t.get("seat_pending") and (e := self._candidate(row, t, inventory))
            ]
            if len(votes) == 1:
                t, e = votes[0]
                i, seat = e["id"], e["seat"]
                t.update(
                    seat=seat,
                    seat_score=t["river_scores"][seat],
                    previous_question=t.pop("seat_pending"),
                )
                t.pop("pending_landing", None)
                self.early[i] = e
                self.announced.add(i)
                self.last = now
                row["reviews"] = [
                    v
                    for v in row["reviews"]
                    if not (v.get("id") == i and v["reason"] == "seat_unseen")
                ]
                row["changes"].append(e)
        self.history.append((row["frame"], now, {t["id"]: t for t in row["tiles"]}))


class Crossing:
    """Track a new throw landing across an occupied, previously named river slot."""

    def __init__(self):
        self.history = deque(maxlen=7)
        self.swap = {}
        self.witness = None
        self.last = None

    def _match(self, row, inventory):
        if self.last is None or row["t_ms"] - self.last < 1400:
            return None
        masked = [
            t
            for t in row["tiles"]
            if t.get("review_reason") == "reveal"
            and t.get("event_uncertain")
            and t["zone"] == "unknown"
            and t["code"] is None
            and t["surface"] == "face"
            and not t.get("border")
            and t.get("seen") in (1, 2)
            and t["id"] not in self.swap
            and direction(t) is not None
        ]
        if len(masked) != 1 or len(self.history) < 4:
            return None
        old = masked[0]
        j = old["id"]
        seat = direction(old)
        here = view(row)
        for new in row["tiles"]:
            i = new["id"]
            if (
                not new["seat"]
                or new["seat"] == seat
                or not strong(new)
                or i in self.swap
                or i not in here.cells
                or i not in inventory.played_ids
                or not 0.75 <= distance(new, old, row["size"][0]) <= 1.8
            ):
                continue
            position = ("river", seat, new["code"])
            prior = inventory.public.get(position, [])
            if len(prior) != 1 or prior[0]["id"] != i or inventory.public.get(key(new)):
                continue
            # No hidden face is read. The occluded slot keeps its old name and
            # timestamp. Only the new public face may generate an event.
            path = [(r, ts[i]) for r, ts in self.history if i in ts]
            flight = [r["frame"] for r, t in path if t["state"] == "carried"]
            if len(flight) < 2:
                continue
            here.cells[j] = (new["code"], seat, *centre(old, row["size"][0]))
            for r, t in reversed(path):
                if (
                    r["frame"] >= flight[0]
                    or row["t_ms"] - r["t_ms"] > 1600
                    or not strong(t)
                    or key(t) != position
                ):
                    continue
                start = view(r)
                if i not in start.cells or j in start.visible:
                    continue
                proof = project(start, i, here, j)
                if (
                    proof
                    and proof["distance"] <= 0.2
                    and not project(start, i, here, i)
                ):
                    return {
                        "origin": evidence(t, r),
                        "landing": evidence(new, row),
                        "other": j,
                        "flight": flight,
                        **proof,
                    }
        return None

    def step(self, row, inventory):
        now = row["t_ms"]
        if any(e["kind"] == "discard" for e in row["changes"]):
            self.last = now
        first = self.witness
        current = self.witness = self._match(row, inventory)
        if (
            first
            and current
            and (
                first["origin"] == current["origin"]
                and first["other"] == current["other"]
                and first["landing"]["id"] == current["landing"]["id"]
                and key(first["landing"]) == key(current["landing"])
                and 90 <= now - first["landing"]["ms"] <= 450
            )
        ):
            new = current["landing"]
            i, j = new["id"], current["other"]
            self.swap.update({i: j, j: i})
            self.last = now
            row["changes"].append(
                {
                    "id": i,
                    "kind": "discard",
                    "code": new["code"],
                    "seat": new["seat"],
                    "t_ms": now,
                    "reported_ms": now,
                    "basis": "crossing_landing",
                    "origin": first["origin"],
                    "projections": [first, current],
                    "support_frame": first["landing"]["frame"],
                }
            )
        if self.swap:
            for obj in row["tiles"] + row["changes"] + row["reviews"]:
                if obj.get("id") in self.swap:
                    obj["crossing_id"] = obj["id"]
                    obj["id"] = self.swap[obj["id"]]
                if obj.get("old_id") in self.swap:
                    obj["old_id"] = self.swap[obj["old_id"]]
            for t in row["tiles"]:
                if (
                    t["id"] in self.swap
                    and t.get("review_reason") == "reveal"
                    and t.get("event_uncertain")
                    and t["code"] is None
                ):
                    t["action_pending"] = t.pop("event_uncertain")
                    t["region_conflict"] = True
        self.history.append(
            (
                {k: row[k] for k in ("frame", "t_ms", "size", "tiles")},
                {t["id"]: t for t in row["tiles"]},
            )
        )
