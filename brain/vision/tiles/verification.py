"""V17 inventory. Keep uncertain transfers out of the confirmed activity log."""

from melds import public_face
from recovery import RecoveryInventory
from returning import distance
from tracking import snapshot
from verified_river import BriefLanding, Crossing, Returns
from verified_sets import CalledSet, HandSeparation


class VerifiedInventory(RecoveryInventory):
    def __init__(self, disabled=()):
        super().__init__(disabled)
        self.call_check = CalledSet()
        self.separation = HandSeparation()
        self.uncertain_move = None
        self.lost = 0
        self.approach = None
        self.previous_view = None

    def _claims(self, row):
        if "transfer" not in self.disabled:
            self._screen(row)
        super()._claims(row)
        self.previous_view = row["frame"]

    def _screen(self, row):
        if any(e["kind"] == "discard" for e in row["changes"]) or not self.discard:
            self.lost = 0
            self.approach = None
            self.uncertain_move = None
            return
        play, start = self.discard
        i, code = play["id"], play["code"]
        current = next((t for t in row["tiles"] if t["id"] == i), None)
        if not current or row["t_ms"] - start > 3000:
            return
        if current["zone"] == "unknown":
            self.lost += 1
        elif current["zone"] == "river" and current["code"] == code:
            self.lost = 0
            self.approach = None
            self.uncertain_move = None
        if public_face(current) and current.get("inferred_link"):
            self.approach = current["seat"]
        first = self.previous_meld.get(i)
        if (
            not first
            or not public_face(current)
            or first["seat"] != current["seat"]
            or current["seat"] == play["seat"]
            or first["code"]
            or current["code"]
        ):
            return
        shift = distance(first, current, row["size"][0])
        # An old ID can settle on the edge of somebody else's existing set
        # after a pan. More anonymous frames of that object add no evidence.
        nearby = sorted(
            t["id"]
            for t in row["tiles"]
            if t["seat"] == current["seat"]
            and public_face(t)
            and t["code"]
            and t["code"] != code
            and any(t["id"] in p.ids and t["code"] in p.codes for p in self.packs)
            and distance(t, current, row["size"][0]) < 1.4
        )
        if self.uncertain_move is None and (
            self.lost >= 2 or shift > 1.5 and nearby or self.approach != current["seat"]
        ):
            self.uncertain_move = i
            self._log(
                row,
                "transfer_pending",
                id=i,
                code=code,
                source=play["seat"],
                seat=current["seat"],
                origin_frame=self.anchors.get(i, {}).get("play_frame"),
                first_frame=self.previous_view,
                unknown=self.lost,
                approach=self.approach,
                displacement=round(shift, 3),
                neighbors=nearby,
            )
        if self.uncertain_move == i:
            self.previous_meld.pop(i, None)

    def _groups(self, row):
        groups = list(super()._groups(row))
        if "faces" in self.disabled:
            yield from groups
            return
        check = self.call_check
        for group, proof in check.observe(row, self.packs, self.new_call, groups):
            seat, codes, _refs, ids = group
            if any(ids & p.ids for p in self.packs):
                continue
            trial = self.trials.get((seat, codes, 0))
            if trial and trial[0] <= proof["first_frame"] and len(trial[2] & ids) >= 2:
                self._log(row, "called_set", seat=seat, **proof)
                groups = [g for g in groups if g[3].isdisjoint(ids)]
                groups.append(group)
        for group in groups:
            old = check.contrary(row, group, self.packs)
            if not old:
                yield group
            elif old.number not in check.warned:
                check.warned.add(old.number)
                self._log(
                    row,
                    "face_dispute",
                    seat=old.seat,
                    pack=old.number,
                    prior=old.witnesses,
                    arrivals=group[2],
                )

    def _commit(self, row, seat, codes, refs, first, previous=None):
        super()._commit(row, seat, codes, refs, first, previous)
        p = self.packs[-1]
        for u in self.notes:
            if u["kind"] == "called_set" and u["arrivals"] == refs:
                self.call_check.confirmed[p.number] = u["origin"]
                u["pack"] = p.number

    def _own(self, entries, confirmed, public, row):
        prior = self.hand.copy()
        own = super()._own(entries, confirmed, public, row)
        if "departure" in self.disabled:
            return own
        self.separation.observe(row)
        if self.hand_time is None or self.opening.waiting is not None:
            return own
        for u in list(self.notes):
            if u["kind"] != "pack_confirmed" or u["seat"] or len(set(u["codes"])) != 1:
                continue
            proof = self.separation.check(row, u, prior, own, self.packs)
            if proof:
                for t in proof["removed"]:
                    own.remove(t)
                self._log(row, "hand_separated", **proof)
        return own


class Verification:
    def __init__(self, disabled=()):
        self.disabled = frozenset(disabled)
        self.inventory = VerifiedInventory(disabled)
        self.returns = Returns()
        self.crossing = Crossing()
        self.landing = BriefLanding()

    def step(self, source):
        if source["reset"]:
            self.__init__(self.disabled)
        row = dict(
            source,
            tiles=[t.copy() for t in source["tiles"]],
            reviews=[e.copy() for e in source["reviews"]],
            changes=[e.copy() for e in source["changes"]],
        )
        if "crossing" not in self.disabled:
            self.crossing.step(row, self.inventory)
        if "returns" not in self.disabled:
            self.returns.step(row, self.inventory)
        if "landing" not in self.disabled:
            self.landing.step(row, self.inventory)
        row["groups"] = snapshot(row["tiles"])
        row["memory"] = self.inventory.step(row)
        return row
