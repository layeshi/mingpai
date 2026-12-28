"""Causal hand overlay. Keep references to actual reads, never create a tile."""

from collections import Counter

from action_memory import evidence
from recovery_hand import continuous
from verified_sets import clear_face


def codes(hand):
    return Counter(t["code"] for t in hand)


def clear_draw(row, own, occupied):
    visible = [t for t in row["tiles"] if t["zone"] == "hand" and t["seat"] == 0]
    if (
        len(visible) == len(own) + 1
        and len(own) >= 4
        and not occupied.intersection(t["id"] for t in visible)
        and all(
            t["code"]
            and t["state"] == "clear"
            and not t.get("border")
            and not t.get("event_uncertain")
            and t["confidence"] >= 0.95
            and (t.get("seat_score") or 0) >= 0.95
            and (t.get("zone_score") or 0) >= 0.95
            for t in visible
        )
        and codes(own) <= codes(visible)
        and continuous(visible)
    ):
        # A disputed old face cannot supply the new tile. Preserve its prior reference.
        reads = [evidence(t, row) for t in visible if clear_face(t)]
        for t in visible:
            if clear_face(t):
                continue
            if codes(visible)[t["code"]] != codes(own)[t["code"]]:
                return own
            previous = next(
                (
                    v
                    for v in own
                    if v["code"] == t["code"]
                    and v["id"] not in {a["id"] for a in reads}
                ),
                None,
            )
            if previous is None:
                return own
            reads.append(previous)
        return reads
    return own


class RiverTransfers:
    """Recheck an observed departure after the recipient's tracks settle."""

    def __init__(self):
        self.actions = []
        self.last_river = {}
        self.claimed = {}

    def step(self, row, public):
        now = row["t_ms"]
        self.actions = [(ms, e) for ms, e in self.actions if now - ms <= 6500]
        self.actions.extend(
            (now, e)
            for e in row["changes"]
            if e["kind"] == "discard"
            or (e.get("previous") == "river" and e.get("zone") == "meld")
        )
        self.last_river = {
            i: ms for i, ms in self.last_river.items() if now - ms <= 6500
        }
        for t in row["tiles"]:
            if t["zone"] == "river" and t["code"]:
                self.last_river[t["id"]] = now

        river = {t["id"]: t for t in public if t["zone"] == "river"}
        updates = list(row["memory"]["updates"])
        for pack in row["memory"]["updates"]:
            if (
                pack["kind"] != "pack_confirmed"
                or len(pack["codes"]) != 3
                or len(set(pack["codes"])) != 1
            ):
                continue
            ids = set(pack["ids"])
            code = pack["codes"][0]
            target = pack["seat"]
            # Two readings in the receiving river must themselves have moved
            # into this specific group. Matching names alone never suffice.
            eligible = []
            for j, (ms, play) in enumerate(self.actions):
                i = play["id"]
                old = river.get(i)
                if (
                    play["kind"] != "discard"
                    or i in ids
                    or not old
                    or old["seat"] == target
                    or old["seat"] != play["seat"]
                    or old["code"] != code
                    or play["code"] != code
                ):
                    continue
                later = self.actions[j + 1 :]
                left = next(
                    (t for t, e in later if e["id"] == i and e["kind"] == "transfer"),
                    None,
                )
                if (
                    left is None
                    or left - ms > 1600
                    or self.last_river.get(i, -1) >= left
                    or old["ms"] >= left
                    or any(
                        e["kind"] == "discard"
                        and (
                            e["id"] not in ids
                            or e["seat"] != target
                            or e["code"] != code
                        )
                        for _, e in later
                    )
                ):
                    continue
                crossings = {
                    e["id"]
                    for t, e in later
                    if t >= left
                    and e["kind"] == "transfer"
                    and e["id"] in ids
                    and e["code"] == code
                    and e["seat"] == target
                }
                if len(crossings) >= 2:
                    eligible.append((old, left, sorted(crossings)))
            if len(eligible) == 1:
                old, left, crossings = eligible[0]
                self.claimed[old["id"]] = (old, pack["pack"])
                updates.append(
                    dict(
                        kind="relinked_set",
                        frame=row["frame"],
                        ms=now,
                        removed=old,
                        seat=target,
                        pack=pack["pack"],
                        departed_ms=left,
                        crossings=crossings,
                    )
                )

        # Suppress only the exact stale observation. A fresh read, another
        # location, or a correction to the group must be evaluated anew.
        packs = {p["pack"]: p for p in row["memory"]["packs"]}
        self.claimed = {
            i: (old, k)
            for i, (old, k) in self.claimed.items()
            if river.get(i) == old and k in packs and old["code"] in packs[k]["codes"]
        }
        return [t for t in public if t["id"] not in self.claimed], updates


class RiverSeatReview:
    """A sustained contrary face track and a separate turn-order witness."""

    def __init__(self):
        self.last = None
        self.reads = {}
        self.revised = {}
        self.streak = {}

    def step(self, row, public, updates):
        now = row["t_ms"]
        if any(
            u["kind"]
            in ("pack_confirmed", "river_to_meld", "river_taken", "relinked_set")
            for u in updates
        ):
            self.last = None
            self.reads.clear()
            self.streak.clear()
        plays = [e for e in row["changes"] if e["kind"] == "discard"]
        if plays:
            single = (
                len(plays) == 1
                and plays[0]["seat"] in range(4)
                and bool(plays[0]["code"])
            )
            if self.last and single and now - self.last["ms"] <= 8000:
                successor = plays[0]["seat"]
                if (self.last["seat"] + 1) % 4 != successor:
                    self.reads[self.last["id"]] = (self.last, successor)
            self.last = dict(plays[0], ms=now) if single else None
        raw = {t["id"]: t for t in row["tiles"] if t["zone"] == "river"}
        active = {t["id"] for t in public if t["zone"] == "river"}
        self.revised = {i: v for i, v in self.revised.items() if i in active}
        self.reads = {
            i: v
            for i, v in self.reads.items()
            if i in active and now - v[0]["ms"] <= 8000
        }
        seen = {}
        for j, old in enumerate(public):
            i = old["id"]
            if old["zone"] != "river":
                continue
            t = raw.get(i)
            if (
                t
                and clear_face(t)
                and t["code"] == old["code"]
                and not t.get("inferred_link")
                and t["seat"] is not None
                and t["seat"] != old["seat"]
                and (t.get("seat_score") or 0) >= 0.95
                and (t.get("zone_score") or 0) >= 0.95
            ):
                key = (i, t["seat"], t["code"])
                start, count = self.streak.get(key, (now, 0))
                seen[key] = start, count + 1
                if i in self.reads and count >= 5 and now - start >= 1000:
                    first, successor = self.reads[i]
                    if (
                        first["code"] == t["code"]
                        and first["seat"] == old["seat"]
                        and (t["seat"] + 1) % 4 == successor
                    ):
                        observation = evidence(t, row)
                        self.revised[i] = observation
                        del self.reads[i]
                        updates.append(
                            dict(
                                kind="seat_rechecked",
                                frame=row["frame"],
                                ms=now,
                                origin=old,
                                observation=observation,
                                successor=successor,
                                first_ms=start,
                            )
                        )
            if i in self.revised:
                witness = self.revised[i]
                if old["ms"] >= witness["ms"] or old["code"] != witness["code"]:
                    del self.revised[i]
                else:
                    public[j] = witness
        self.streak = seen


class TurnMemory:
    def __init__(self):
        self.anchor = []
        self.at = None
        self.last = None
        self.played = None
        self.last_result = None
        self.river = Counter()
        self.anchor_river = Counter()
        self.transfers = RiverTransfers()
        self.seats = RiverSeatReview()
        self.claim = None
        self.standing = []

    def after_call(self, row, size, occupied):
        # Start with a complete standing hand before the transfer. Remove only
        # the two faces contributed by the wearer to the observed set.
        for u in row["memory"]["updates"]:
            if u.get("seat") != 0:
                continue
            if u["kind"] == "river_to_meld":
                self.claim = row["t_ms"], u, self.standing
            if not self.claim or u["kind"] != "pack_confirmed":
                continue
            when, source, before = self.claim
            self.claim = None
            if (
                len(before) != size + 2
                or len(u["codes"]) != 3
                or row["t_ms"] - min(t["ms"] for t in before) > 9000
                or row["t_ms"] - when > 5000
                or source["id"] not in u["ids"]
                or source["code"] not in u["codes"]
            ):
                continue
            remove = Counter(u["codes"])
            remove[source["code"]] -= 1
            rest = []
            for t in sorted(before, key=lambda t: t["id"] not in occupied):
                if remove[t["code"]] > 0:
                    remove[t["code"]] -= 1
                else:
                    rest.append(t)
            if len(rest) == size and not occupied.intersection(t["id"] for t in rest):
                return rest
        return []

    def step(self, row):
        now, frame = row["t_ms"], row["frame"]
        if (
            row.get("duplicate")
            and self.last_result
            and not row["reset"]
            and self.last[0] == row["segment"]
        ):
            return dict(row, memory=dict(self.last_result, updates=[]))
        if (
            row["reset"]
            or self.last
            and (self.last[0] != row["segment"] or not 0 < now - self.last[1] <= 700)
        ):
            self.__init__()
        self.last = row["segment"], now
        memory = row["memory"]
        own = [t for t in memory["items"] if t["zone"] == "hand"]
        public = [t for t in memory["items"] if t["zone"] != "hand"]
        public, updates = self.transfers.step(row, public)
        self.seats.step(row, public, updates)
        occupied = {t["id"] for t in public}
        size = 14 - 3 * sum(p["seat"] == 0 for p in memory["packs"])
        plays = [e for e in row["changes"] if e["kind"] == "discard"]
        # Reacquisition with a new tracking number is not a second throw.
        river = [t for t in public if t["seat"] == 0 and t["zone"] == "river"]
        delta = codes(river) - self.river
        self.river = codes(river)
        if self.anchor and now - self.at[1] > 3500:
            self.anchor = []
        if self.anchor and not plays and delta.total() == 1:
            # Returning to a previously visible river after a brief loss does
            # not establish a new throw. Check the count at the decision too.
            fresh = self.river - self.anchor_river
            landed = [
                t
                for t in river
                if delta[t["code"]] and fresh[t["code"]] and t["frame"] == frame
            ]
            if len(landed) == 1:
                plays = landed
        state = "observing"
        if self.played:
            when, rest = self.played
            if (
                len(rest) != size - 1
                or memory["hand_pending"]
                or not own
                or max(t["ms"] for t in own) > when
                or occupied.intersection(t["id"] for t in rest)
            ):
                self.played = None
            else:
                own = rest
        if memory["hand_pending"] or len(self.anchor) != size:
            self.anchor = []
        if memory["hand_pending"] or plays:
            self.claim = None
            if memory["hand_pending"] or any(e["seat"] == 0 for e in plays):
                self.standing = []
        if self.anchor and plays:
            event = plays[0]
            if len(plays) == 1 and event["seat"] == 0:
                matches = [t for t in self.anchor if t["code"] == event["code"]]
                if matches:
                    lost = next(
                        (t for t in matches if t["id"] == event["id"]), matches[0]
                    )
                    rest = [t for t in self.anchor if t is not lost]
                    if not occupied.intersection(t["id"] for t in rest):
                        own = rest
                        self.played = now, rest
                        state = "played"
            self.anchor = []
        elif not memory["hand_pending"] and not plays:
            called = self.after_call(row, size, occupied)
            if len(own) == size - 1:
                if now - min(t["ms"] for t in own) <= 5000:
                    self.standing = own
                own = clear_draw(row, own, occupied)
            if len(own) == size and max(t["ms"] for t in own) == now:
                self.anchor = own
                self.at = frame, now
                state = "ready"
            elif called and (
                codes(own) <= codes(called) or codes(called) <= codes(own)
            ):
                self.anchor = own = called
                self.at = frame, now
                state = "ready"
            elif self.anchor:
                if (
                    now - self.at[1] <= 900
                    and codes(own) <= codes(self.anchor)
                    and not occupied.intersection(t["id"] for t in self.anchor)
                ):
                    own = self.anchor
                    state = "pending"
                elif codes(own) != codes(self.anchor) or occupied.intersection(
                    t["id"] for t in self.anchor
                ):
                    self.anchor = []
                # If V17 is still showing that exact stale hand, retain the
                # reference only to process a delayed landing. Do not publish
                # another ready hand or extend the short occlusion window.
        if state == "ready":
            self.anchor_river = self.river
        # Preserve all conflicting observations, but do not make one the
        # source of a new decision or carry it into later corrected frames.
        items = public + own
        conflicts = {c for c, n in codes(items).items() if n > 4}
        if conflicts:
            # A dispute entirely between public positions is not a reason
            # to forget a different, correctly observed hand.
            if any(t["code"] in conflicts for t in own):
                self.anchor = []
                self.standing = []
                self.claim = None
            elif state == "ready":
                self.anchor_river = self.river
            state = "conflict"
        elif len(own) == size and state == "observing":
            state = "stale"
        turn = {"state": state}
        if state in ("ready", "pending"):
            turn.update(frame=self.at[0], ms=self.at[1])
        self.last_result = dict(
            memory,
            items=items,
            updates=updates,
            turn=turn,
            stale=sum(t["ms"] < now for t in items),
            conflict=bool(conflicts),
        )
        return dict(row, memory=self.last_result)
