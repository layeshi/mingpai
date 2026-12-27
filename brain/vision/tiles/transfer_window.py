"""Resolve a move during the gap between a visible transfer and group registration."""

from action_memory import evidence, key, readable
from melds import public_face
from packs import alignment
from reconcile import ReconciledInventory
from returning import distance
from river_stay import strong


class TransferInventory(ReconciledInventory):
    def __init__(self):
        super().__init__()
        self.reinstate = {}
        self.confirmations = {}
        self.previous_faces = set()
        self.early_own = None

    def _retire(self, row, i, why):
        old = self.slots[i]
        if why == "position" and old.following and not old.extended:
            self.reinstate[i] = old
        super()._retire(row, i, why)

    def _reaffirm(self, row):
        # An isolated seat wobble must not itself establish a fresh timestamp.
        # Require the actual track to return to its confirmed seat repeatedly.
        current = {v["id"]: v for v in row["tiles"]}
        for i, slot in list(self.reinstate.items()):
            t = current.get(i)
            where = key(slot.play)
            saved = next((v for v in self.public.get(where, []) if v["id"] == i), None)
            if (
                not saved
                or row["t_ms"] - saved["ms"] > 30000
                or i in self.slots
                or len(self.public[where]) != 1
                or any(v.get("old_id") == i for v in current.values())
                or (
                    t
                    and (
                        t.get("old_id") is not None
                        or t["zone"] in ("hand", "meld")
                        or t["code"] not in (None, slot.play["code"])
                    )
                )
            ):
                self.reinstate.pop(i)
                self.confirmations.pop(i, None)
                continue
            if not t or not strong(t) or key(t) != where:
                self.confirmations.pop(i, None)
                continue
            checks = self.confirmations.setdefault(i, [])
            checks.append(row["frame"])
            if len(checks) >= 5:
                slot.latest = saved
                self.slots[i] = self.reinstate.pop(i)
                self.confirmations.pop(i)
                self._log(
                    row,
                    "river_reaffirmed",
                    origin=slot.play,
                    observation=evidence(t, row),
                    frames=checks,
                )

    def _observe(self, row, entries):
        kept = []
        by_id = {t["id"]: t for t in row["tiles"]}
        for v in entries:
            t = by_id[v["id"]]
            # A pending re-entry may still be rejected as a flip. Do not
            # replace an independent, already reported item with it yet.
            if v["zone"] == "river" and t.get("pending_landing"):
                prior = self.public.get(key(v), [])
                if any(
                    x["id"] in self.played_ids
                    and x["id"] != t["id"]
                    and x["id"] not in by_id
                    for x in prior
                ):
                    continue
            kept.append(v)
        return super()._observe(row, kept)

    def _advance(self, row, items):
        # New names at a specific exposed seat, not a four-copy bound.
        p = self.departure.pending
        now = row["t_ms"]
        if not p or now - p.source["ms"] < 550 or len(p.arrivals) != 1:
            return
        a = p.source
        dest, arrivals = next(iter(p.arrivals.items()))
        if not dest or dest == a["seat"] or dest in p.old_seats:
            return
        where = key(a)
        src = next((v for v in items if v["id"] == a["id"] and key(v) == where), None)
        if (
            not src
            or now - src["ms"] < 500
            or any(
                key(v) == where and v["id"] != a["id"] and v["id"] not in p.existing
                for v in items
            )
            or any(
                t["zone"] == "river"
                and (
                    t["id"] == a["id"]
                    or readable(t)
                    and key(t) == where
                    and t["id"] not in p.existing
                )
                for t in row["tiles"]
            )
        ):
            return
        observed = {
            t["id"]: t
            for t in row["tiles"]
            if public_face(t)
            and t["seat"] == dest
            and t["zone_score"] >= 0.78
            and t["seat_score"] >= 0.9
        }
        joint = [
            v["id"]
            for v in arrivals
            if v["frame"] == row["frame"]
            and v["id"] in observed
            and v["id"] not in self.previous_faces
        ]
        if (
            len({v["frame"] for v in arrivals if v["ms"] > src["ms"]}) < 3
            or len(set(joint)) < 2
        ):
            return
        # Two unrelated singletons at the same exposed seat cannot prove a take.
        if not any(
            0.65 <= distance(observed[i], observed[j], row["size"][0]) <= 2.6
            for i in joint
            for j in joint
            if i < j
        ):
            return
        items.remove(src)
        self.public[where].remove(src)
        if not self.public[where]:
            del self.public[where]
        for mapping in (self.anchors, self.offers, self.slots, self.reinstate):
            mapping.pop(src["id"], None)
        self.departure.pending = None
        self.removed[src["id"]] = (src, now)
        self._log(
            row,
            "group_arrival",
            removed=src,
            origin=a,
            arrivals=arrivals,
            seat=dest,
            receiving=joint,
        )

    def _public(self, entries, confirmed, row):
        if any(e["kind"] == "discard" for e in row["changes"]):
            self.previous_faces = {
                v["id"]
                for (z, _, _), items in self.public.items()
                if z == "meld"
                for v in items
            }
        self._reaffirm(row)
        items = super()._public(entries, confirmed, row)
        self._advance(row, items)
        return items

    def _own(self, entries, confirmed, public, row):
        own = super()._own(entries, confirmed, public, row)
        call = self.new_call.get(0)
        if (
            not call
            or call.get("kind") != "river_to_meld"
            or self.hand_time is None
            or self.hand_time >= call["ms"]
            or row["t_ms"] - call["ms"] > 5200
            or self.opening.waiting is not None
        ):
            return own
        c = call["code"]
        visible = {t["id"]: t for t in row["tiles"]}
        observed = [
            v
            for v in public
            if v["zone"] == "meld"
            and v["seat"] == 0
            and v["code"] == c
            and v["frame"] == row["frame"]
            and v["id"] in visible
        ]
        if len(observed) != 3 or not any(v["id"] == call["id"] for v in observed):
            return own
        if not all(public_face(visible[v["id"]]) for v in observed):
            return own
        if alignment([visible[v["id"]] for v in observed]) is None:
            return own
        old = [
            v
            for v in own
            if v["code"] == c and v["ms"] < call["ms"] and v["id"] not in visible
        ]
        if len(old) != 2 or sum(v["code"] == c for v in own) != 2:
            return own
        if self.early_own == call["frame"]:
            return own
        self.early_own = call["frame"]
        self._log(
            row,
            "hand_arrival",
            removed=old,
            arrivals=observed,
            transfer_frame=call["frame"],
        )
        for v in old:
            own.remove(v)
        return own
