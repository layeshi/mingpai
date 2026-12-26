"""Causal reconciliation of observed river, exposed sets and the wearer's hand."""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations

from action_memory import PUBLIC_MS, evidence, key, readable
from melds import public_face
from packs import PackInventory, alignment, pattern


@dataclass
class Offer:
    origin: dict
    reported: bool
    support: int
    arrival: dict


class MoveInventory(PackInventory):
    def __init__(self):
        super().__init__()
        self.anchors = {}
        self.diverted = set()
        self.river_seen = {}
        self.offers = {}
        self.hand_views = {}
        self.exposure = {}
        self.tracked_calls = {}
        self.active = None

    def _log(self, row, kind, **data):
        self.notes.append(dict(kind=kind, frame=row["frame"], ms=row["t_ms"], **data))

    def _observe(self, row, entries):
        now = row["t_ms"]
        plays = {e["id"]: e for e in row["changes"] if e["kind"] == "discard"}
        # A later throw closes the window. Keep a pending call only if
        # a matching destination had already appeared before that throw.
        if plays:
            self.active = None
            self.offers = {i: q for i, q in self.offers.items() if q.arrival}
        self.offers = {
            i: q for i, q in self.offers.items() if now - q.origin["ms"] <= 10500
        }
        self.anchors = {
            i: t for i, t in self.anchors.items() if now - t["ms"] <= PUBLIC_MS
        }
        self.diverted.intersection_update(self.anchors)
        self.hand_views = {
            i: t for i, t in self.hand_views.items() if now - t["ms"] <= 5200
        }
        self.river_seen = {
            i: t for i, t in self.river_seen.items() if now - t["ms"] <= PUBLIC_MS
        }
        self.exposure = {
            i: t for i, t in self.exposure.items() if now - t["last"] <= 12000
        }
        fresh = []
        for t in row["tiles"]:
            i = t["id"]
            if t.get("old_id") is not None:
                for changed in (i, t["old_id"]):
                    self.anchors.pop(changed, None)
                    self.hand_views.pop(changed, None)
            if not readable(t):
                continue
            if (
                t["zone"] == "hand"
                and t["state"] == "clear"
                and not t.get("border")
                and t["seat_score"] >= 0.9
                and t["zone_score"] >= 0.85
                and (t.get("confidence") or 0) >= 0.95
            ):
                self.hand_views[i] = evidence(t, row)
            if public_face(t):
                prior = self.exposure.get(i)
                if not prior or prior["seat"] != t["seat"]:
                    self.exposure[i] = {"seat": t["seat"], "first": now, "last": now}
                else:
                    prior["last"] = now
                continue
            if t["zone"] != "river":
                continue
            v = evidence(t, row)
            if i in plays and (t["seat"], t["code"]) == (
                plays[i]["seat"],
                plays[i]["code"],
            ):
                self.anchors[i] = dict(v, play_frame=v["frame"])
                self.diverted.discard(i)
                self.offers[i] = Offer(v, True, row["frame"], {})
                self.active = i
            elif i in self.anchors and key(v) == key(self.anchors[i]):
                self.diverted.discard(i)
                self.anchors[i] = dict(v, play_frame=self.anchors[i]["play_frame"])
            # A two-frame observation can support a later count change even
            # when it was too brief to produce a discard event at the time.
            strong = (
                t["state"] == "clear"
                and not t.get("border")
                and not t.get("inferred_link")
                and t["zone_score"] >= 0.9
                and t["seat_score"] >= 0.9
                and (t.get("confidence") or 0) >= 0.94
            )
            previous = self.river_seen.get(i)
            if (
                i not in plays
                and i not in self.anchors
                and i not in self.offers
                and strong
                and previous
                and previous["strong"]
                and previous["first"] == previous["frame"]
                and key(previous) == key(v)
                and previous["frame"] == row["frame"] - 1
                and 90 <= now - previous["ms"] <= 450
                and t["seat"] != 0
                and not self.public.get(key(t))
                and i not in self.exposure
            ):
                fresh.append(Offer(v, False, previous["frame"], {}))
            self.river_seen[i] = dict(
                v, strong=strong, first=previous["first"] if previous else v["frame"]
            )
        if not plays and len(fresh) == 1:
            offer = fresh[0]
            self.offers[offer.origin["id"]] = offer
        for offer in self.offers.values():
            a = offer.origin
            if (
                not offer.reported
                or self.active != a["id"]
                or not 0 < now - a["ms"] <= 5800
            ):
                continue
            for t in row["tiles"]:
                if (
                    public_face(t)
                    and t["seat"] != a["seat"]
                    and t["code"] == a["code"]
                    and t["zone_score"] >= 0.75
                    and t["seat_score"] >= 0.85
                    and self.exposure[t["id"]]["first"] > a["ms"]
                ):
                    offer.arrival.setdefault(t["id"], evidence(t, row))
        kept = []
        for e in entries:
            i = e["id"]
            anchor = self.anchors.get(i)
            if (
                anchor
                and e["zone"] == "river"
                and e["code"] == anchor["code"]
                and e["seat"] != anchor["seat"]
                and any(t["id"] == i for t in self.public.get(key(anchor), []))
            ):
                if i not in self.diverted:
                    self._log(row, "river_seat_kept", origin=anchor, observation=e)
                    self.diverted.add(i)
                continue
            kept.append(e)
        return kept

    def _eligible(self, row, seat, codes, ids):
        now = row["t_ms"]
        candidates = []
        for offer in self.offers.values():
            a = offer.origin
            if a["seat"] == seat or a["code"] not in codes:
                continue
            if any(t["id"] == a["id"] and t["zone"] == "river" for t in row["tiles"]):
                continue
            src = next(
                (v for v in self.public.get(key(a), []) if v["id"] == a["id"]), None
            )
            if not src or now - src["ms"] < 180:
                continue
            # A changed detector ID at the source is not proof of removal.
            # Other previously present copies may legitimately remain.
            remaining = {
                v["id"]
                for v in self.public[key(a)]
                if v["id"] != a["id"] and v["ms"] <= a["ms"]
            }
            if any(
                readable(t) and key(t) == key(a) and t["id"] not in remaining
                for t in row["tiles"]
            ):
                continue
            # Do not reuse an old pack merely because its name matches a
            # recent throw. Require new tracks at the destination as well.
            if (
                sum(self.exposure.get(i, {}).get("first", -1) > a["ms"] for i in ids)
                < 2
            ):
                continue
            arrival = next(
                (v for i, v in offer.arrival.items() if i in ids and v["seat"] == seat),
                None,
            )
            if offer.reported:
                if not arrival:
                    continue
                if self.active != a["id"] and (len(set(codes)) != 1 or seat == 0):
                    continue
            else:
                if seat or now - a["ms"] > 5400:
                    continue
                held = [
                    v
                    for v in self.hand_views.values()
                    if v["ms"] >= a["ms"] and 250 <= now - v["ms"] <= 4800
                ]
                need = Counter(codes) - Counter([a["code"]])
                if (
                    self.hand_time is None
                    or not need <= Counter(t["code"] for t in self.hand)
                    or not need <= Counter(t["code"] for t in held)
                    or not any(t["id"] in ids and need[t["code"]] for t in held)
                ):
                    continue
                if any(
                    t["seat"] == 0
                    and t["zone"] == "hand"
                    and t["id"] in {v["id"] for v in held}
                    and need[t["code"]]
                    for t in row["tiles"]
                ):
                    continue
                arrival = next(
                    (
                        evidence(t, row)
                        for t in row["tiles"]
                        if t["id"] in ids and t["code"] == a["code"]
                    ),
                    None,
                )
                if not arrival:
                    continue
            candidates.append((offer, src, arrival))
        return candidates[0] if len(candidates) == 1 else None

    def _remember(self, row):
        for u in self.notes:
            if u["kind"] == "river_to_meld":
                self.offers.pop(u["id"], None)
                self.anchors.pop(u["id"], None)
        # V12 screens the wearer's initial row against false chows. Pass
        # only a witnessed alternative to a same-ID transfer to that screen.
        provisional = None
        if self.full_start and 0 not in self.new_call and self.offers:
            own = [
                t
                for t in row["tiles"]
                if public_face(t)
                and t["seat"] == 0
                and t["code"]
                and t["zone_score"] >= 0.82
                and t["seat_score"] >= 0.9
            ]
            if 3 <= len(own) <= 14:
                for seq in combinations(own, 3):
                    codes = [t["code"] for t in seq]
                    if not pattern(codes) or alignment(seq) is None:
                        continue
                    pair = self._eligible(row, 0, codes, {t["id"] for t in seq})
                    if pair:
                        provisional = pair[0].origin
                        self.new_call[0] = provisional
                        break
        super()._remember(row)
        if provisional and self.new_call.get(0) is provisional:
            self.new_call.pop(0)

    def _commit(self, row, seat, codes, refs, first, previous=None):
        direct = self.new_call.get(seat)
        pair = (
            None
            if previous
            else self._eligible(row, seat, codes, {t["id"] for t in refs})
        )
        super()._commit(row, seat, codes, refs, first, previous)
        p = self.packs[-1]
        if pair:
            offer, src, arrival = pair
            where = key(src)
            self.public[where].remove(src)
            if not self.public[where]:
                del self.public[where]
            self.offers.pop(src["id"], None)
            self.anchors.pop(src["id"], None)
            # The exposed group was confirmed separately. Only withdraw
            # the observed river copy, never reuse its ID at the new place.
            self._log(
                row,
                "river_taken",
                seat=seat,
                pack=p.number,
                origin=offer.origin,
                support_frame=offer.support,
                reported=offer.reported,
                removed=src,
                arrival=arrival,
                codes=list(codes),
                ids=[t["id"] for t in refs],
            )
            if not seat:
                self.tracked_calls[p.number] = offer.origin
        elif (
            not seat
            and not previous
            and direct
            and direct.get("kind") == "river_to_meld"
            and direct["code"] in codes
        ):
            self.tracked_calls[p.number] = direct

    def _public(self, entries, confirmed, row):
        former = {p.number: p.ids for p in self.packs}
        visible = {t["id"] for t in row["tiles"]}
        filtered = self._observe(row, entries)
        items = super()._public(filtered, confirmed, row)
        taken = {u["removed"]["id"] for u in self.notes if u["kind"] == "river_taken"}
        kept = []
        for v in items:
            if v["zone"] == "river" and v["id"] in taken:
                continue
            if v["zone"] == "meld" and not v.get("pack"):
                p = next(
                    (
                        p
                        for p in self.packs
                        if p.seat == v["seat"]
                        and v["code"] in p.codes
                        and v["ms"] < p.ms
                        and v["id"] not in visible
                        and v["id"] in former.get(p.number, set())
                        and len(p.ids - former[p.number]) >= 2
                    ),
                    None,
                )
                if p:
                    self._log(
                        row,
                        "pack_reacquired",
                        seat=p.seat,
                        pack=p.number,
                        removed=v,
                        ids=[t["id"] for t in p.witnesses],
                    )
                    continue
            kept.append(v)
        return kept

    def _own(self, entries, confirmed, public, row):
        before = self.hand.copy()
        own = super()._own(entries, confirmed, public, row)
        now = row["t_ms"]
        # Never subtract the external discard, a newly redrawn copy, or
        # anything already removed by direct ID continuity.
        for note in list(self.notes):
            if note["kind"] not in ("pack_confirmed", "pack_upgraded") or note["seat"]:
                continue
            call = self.tracked_calls.get(note["pack"])
            if not call or self.hand_time is None or self.opening.waiting is not None:
                continue
            inc = Counter(note["codes"]) - Counter(note["previous"] or [call["code"]])
            if not inc:
                continue
            visible = {
                t["id"] for t in row["tiles"] if t["zone"] == "hand" and t["seat"] == 0
            }
            base = 13 - 3 * self.meld_count
            if len(before) <= base or self.hand_time == now:
                continue
            if note["kind"] == "pack_confirmed" and (
                now - call["ms"] > 8500
                or self.hand_time > call["ms"]
                and len(before) <= base + 1
            ):
                continue
            available = Counter(t["code"] for t in before)
            remaining = inc - (available - Counter(t["code"] for t in own))
            if not inc <= available or not remaining:
                continue
            remove = []
            for c, n in remaining.items():
                old = [
                    t
                    for t in own
                    if t["code"] == c
                    and t["id"] not in visible
                    and now - t["ms"] >= 250
                ]
                if len(old) == n:
                    remove.extend(old)
            if len(remove) != remaining.total() or len(own) - len(remove) < base:
                continue
            for t in remove:
                own.remove(t)
            self._log(
                row,
                "hand_to_pack",
                pack=note["pack"],
                seat=0,
                removed=remove,
                codes=note["codes"],
                call_frame=call["frame"],
                called=call["code"],
            )
        return own
