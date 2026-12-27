"""Recover visible sets, hands and river positions from past observations only."""

from action_memory import evidence, key, readable
from melds import public_face
from position_check import PositionInventory
from recovery_hand import HandRow, exchange, missing_edge
from recovery_packs import Fourth, Staggered, independent
from recovery_river import Chow, Landings
from tracking import snapshot


class RecoveryInventory(PositionInventory):
    def __init__(self, disabled=()):
        super().__init__()
        self.disabled = frozenset(disabled)
        self.fourth = Fourth()
        self.staggered = Staggered()
        self.chow = Chow()
        self.last_separate = None
        self.dropped = None

    def step(self, row):
        if row["reset"]:
            self.__init__(self.disabled)
            row = dict(row, reset=False)
        return super().step(row)

    def _remember(self, row):
        if "kong" not in self.disabled:
            self.fourth.observe(row)
            current = {t["id"]: t for t in row["tiles"] if public_face(t)}
            for pack in list(self.packs):
                if len(pack.codes) != 4:
                    continue
                counter = self.fourth.reversal(row, pack, current)
                if counter:
                    refs, fourth, proof = counter
                    self._log(
                        row,
                        "kong_reverted",
                        pack=pack.number,
                        removed=fourth,
                        arrivals=refs,
                        contrary=proof,
                    )
                    self._commit(row, pack.seat, pack.codes[:3], refs, pack.first, pack)
        super()._remember(row)

    def _groups(self, row):
        proposals = list(super()._groups(row))
        if "meld" not in self.disabled:
            if self.full_start and self.played_ids:
                second = independent(row, self.packs, proposals)
                if second:
                    proposals.append(second)
                    self._support(
                        row,
                        second,
                        "additional_set",
                        occupied=[p.dump() for p in self.packs if not p.seat],
                    )
            for group, pairs in self.staggered.step(
                row, self.new_call, proposals, self.packs
            ):
                proposals.append(group)
                self._support(row, group, "staggered_set", pairs=pairs)
        for g in proposals:
            seat, codes, refs, ids = g
            if "kong" not in self.disabled and len(codes) == 4:
                prior = next(
                    (p for p in self.packs if p.seat == seat and p.codes == codes[:3]),
                    None,
                )
                if prior:
                    visible = {t["id"]: t for t in row["tiles"] if public_face(t)}
                    proof = self.fourth.check(row, prior, refs, self.packs, visible)
                    if not proof:
                        self._log(
                            row,
                            "kong_pending",
                            pack=prior.number,
                            arrivals=refs,
                            previous_set=prior.dump(),
                            prior=prior.witnesses,
                        )
                        trial = self.trials.get((seat, codes, 0))
                        if trial and len(ids & trial[2]) >= 2:
                            continue
                    else:
                        self.fourth.verified[prior.number] = proof
            yield g

    def _support(self, row, group, kind, **data):
        seat, codes, refs, ids = group
        trial = self.trials.get(
            (seat, codes, sum(p.seat == seat and p.codes == codes for p in self.packs))
        )
        if trial and len(ids & trial[2]) >= 2 and 90 <= row["t_ms"] - trial[1] <= 1000:
            self._log(row, kind, seat=seat, arrivals=refs, first_frame=trial[0], **data)

    def _commit(self, row, seat, codes, refs, first, previous=None):
        if (
            previous
            and len(codes) == 4
            and previous.codes == codes[:3]
            and "kong" not in self.disabled
        ):
            a, b, start, mode = self.fourth.verified.pop(previous.number)
            self.fourth.added[previous.number] = b
            self._log(
                row,
                "fourth_checked",
                pack=previous.number,
                prior=a,
                observation=b,
                first_frame=start,
                mode=mode,
                arrivals=refs,
            )
        super()._commit(row, seat, codes, refs, first, previous)

    def _public(self, entries, confirmed, row):
        if "river" not in self.disabled:
            # Pair confirmation already checked both locations in consecutive
            # frames. The companion carries the old ID again on this frame.
            confirmed = confirmed | {
                e["companion"]["id"]
                for e in row["changes"]
                if e.get("basis") == "paired_landing"
            }
        items = super()._public(entries, confirmed, row)
        if "river" not in self.disabled:
            claim = self.chow.take(row, self.departure.pending, items)
            if claim:
                src = claim["removed"]
                i = src["id"]
                items.remove(src)
                self.public[key(src)].remove(src)
                if not self.public[key(src)]:
                    del self.public[key(src)]
                for mapping in (self.slots, self.offers, self.anchors, self.reinstate):
                    mapping.pop(i, None)
                self.removed[i] = (src, row["t_ms"])
                self.departure.pending = None
                self._log(row, "chow_taken", **claim)
        return items

    def _own(self, entries, confirmed, public, row):
        prior = self.hand.copy()
        when = self.hand_time
        if "hand" not in self.disabled:
            if any(u["kind"] == "separate_row" for u in self.notes):
                self.last_separate = row["t_ms"]
            change = exchange(self, row, entries, confirmed, public)
            if change:
                confirmed = confirmed | {v["id"] for v in change["arrivals"]}
                self._log(row, "exchange_row", **change)
        own = super()._own(entries, confirmed, public, row)
        if "hand" not in self.disabled:
            edge = missing_edge(self, prior, when, own, public, row)
            if edge:
                self._log(row, "pending_hand_edge", observation=edge)
                self.notes = [u for u in self.notes if u["kind"] != "hand_confirmed"]
                own = self.hand = prior
                self.hand_time = when
            self._edge_return(row, prior, own, confirmed, public)
        return own

    def _edge_return(self, row, prior, own, confirmed, public):
        # A partial row may have dropped one end of a pair. Restore it
        # only when both physical positions have come back simultaneously.
        now = row["t_ms"]
        base = 13 - 3 * self.meld_count
        if (
            self.opening.waiting
            or self.hand_time is None
            or any(e["kind"] == "discard" and e["seat"] == 0 for e in row["changes"])
        ):
            self.dropped = None
            return
        if (
            len(prior) == base + 1
            and len(own) == base
            and any(
                u["kind"] == "hand_confirmed" and u.get("retained") for u in self.notes
            )
        ):
            lost = [v for v in prior if v["id"] not in {t["id"] for t in own}]
            if len(lost) == 1:
                self.dropped = (now, lost[0])
        if self.dropped and now - self.dropped[0] > 900:
            self.dropped = None
        if self.dropped and len(own) == base:
            lost = self.dropped[1]
            both = [
                t
                for t in row["tiles"]
                if readable(t)
                and key(t) == key(lost)
                and t["id"] in confirmed
                and t["state"] == "clear"
                and (t["confidence"] or 0) >= 0.97
            ]
            t = next((t for t in both if t["id"] == lost["id"]), None)
            if (
                t
                and len(both) > sum(key(v) == key(lost) for v in own)
                and all(v["id"] != t["id"] for v in public + own)
            ):
                obs = evidence(t, row)
                own.append(obs)
                self._log(
                    row,
                    "edge_return",
                    origin=lost,
                    observation=obs,
                    arrivals=[evidence(v, row) for v in both],
                )
                self.dropped = None
        if len(own) == base + 1:
            for e in row["changes"]:
                if (
                    e["kind"] != "transfer"
                    or e.get("previous") != "hand"
                    or e.get("zone") != "river"
                    or e.get("seat") != 0
                ):
                    continue
                old = next(
                    (v for v in own if v["id"] == e["id"] and v["code"] == e["code"]),
                    None,
                )
                new = next(
                    (
                        t
                        for t in row["tiles"]
                        if t["id"] == e["id"]
                        and readable(t)
                        and t["zone"] == "river"
                        and t["seat"] == 0
                        and t["code"] == e["code"]
                        and t["seat_score"] >= 0.95
                        and t["zone_score"] >= 0.95
                        and (t["confidence"] or 0) >= 0.98
                    ),
                    None,
                )
                if old and new and now - old["ms"] <= 2400:
                    own.remove(old)
                    self._log(
                        row,
                        "held_departure",
                        origin=old,
                        observation=evidence(new, row),
                    )
                    break


class Recovery:
    def __init__(self, disabled=()):
        self.disabled = frozenset(disabled)
        self.inventory = RecoveryInventory(disabled)
        self.hand_row = HandRow()
        self.landings = Landings()

    def step(self, source):
        if source["reset"]:
            self.__init__(self.disabled)
        row = dict(
            source,
            tiles=[t.copy() for t in source["tiles"]],
            reviews=list(source["reviews"]),
            changes=list(source["changes"]),
        )
        if "hand" not in self.disabled:
            self.hand_row.step(row, self.inventory)
        if "river" not in self.disabled:
            self.landings.step(row)
        row["groups"] = snapshot(row["tiles"])
        row["memory"] = self.inventory.step(row)
        return row
