"""Reconcile observed exposed groups and the wearer's stale hand evidence."""

from collections import Counter

from action_memory import PUBLIC_MS, key
from melds import ClaimInventory, public_face


def fits(code, called):
    return code[0] == called[0] and abs(int(code[1]) - int(called[1])) <= 2


def supported(code, names):
    """Does a complete observed triple support this previously unseen face?"""
    suit = code[0]
    rank = int(code[1])
    return names[code] >= 3 or any(
        all(names[suit + str(v)] for v in range(first, first + 3))
        for first in range(max(1, rank - 2), min(7, rank) + 1)
    )


class Continuity(ClaimInventory):
    def __init__(self):
        super().__init__()
        self.calls = {}
        self.held_ms = {}
        self.withdrawal = None

    def _claims(self, row):
        # A number reassigned on this frame is not itself a second
        # observation. Require two confirmations at the new location.
        for t in row["tiles"]:
            if t.get("link_reason") in ("slot_swap", "river_gap"):
                for i in (t["id"], t["old_id"]):
                    self.previous_meld.pop(i, None)
                    self.recent.pop(i, None)
        super()._claims(row)
        for e in self.notes:
            if e["kind"] == "river_to_meld":
                self.calls[e["seat"], e["code"]] = e["ms"]

    def _public(self, entries, confirmed, row):
        now = row["t_ms"]
        self.calls = {k: v for k, v in self.calls.items() if now - v <= PUBLIC_MS}
        # Remember the set BEFORE the claimed tile arrives. Never subtract
        # the public discard itself from our previous hand.
        previous = Counter(
            {k[2]: len(seq) for k, seq in self.public.items() if k[:2] == ("meld", 0)}
        )
        strong = Counter(
            (t["seat"], t["code"])
            for t in row["tiles"]
            if public_face(t) and t["code"] and t["id"] in confirmed
        )
        kept = []
        for t in entries:
            if t["zone"] == "meld" and key(t) not in self.public:
                known = [code for s, code in self.calls if s == t["seat"]]
                if known and not any(fits(t["code"], c) for c in known):
                    other = Counter(
                        {c: n for (s, c), n in strong.items() if s == t["seat"]}
                    )
                    if not supported(t["code"], other):
                        continue
            kept.append(t)
        public = super()._public(kept, confirmed, row)
        for e in self.notes:
            if (
                e["kind"] == "river_to_meld"
                and e["seat"] == 0
                and self.hand_time is not None
            ):
                previous[e["code"]] += 1
                self.withdrawal = (
                    now,
                    e["code"],
                    previous,
                    Counter(t["code"] for t in self.hand),
                )
        return public

    def _own(self, entries, confirmed, public, row):
        now = row["t_ms"]
        self.held_ms = {k: v for k, v in self.held_ms.items() if now - v <= 4000}
        for t in entries:
            if t["zone"] == "hand":
                self.held_ms[t["id"]] = now
        own = super()._own(entries, confirmed, public, row)
        if not self.withdrawal:
            return own
        start, called, baseline, old = self.withdrawal
        if (
            now - start > 5500
            or self.hand_time is None
            or self.hand_time >= start
            or any(e["kind"] == "discard" for e in row["changes"])
        ):
            self.withdrawal = None
            return own
        on_table = Counter(
            t["code"] for t in public if t["zone"] == "meld" and t["seat"] == 0
        )
        current = Counter(t["code"] for t in own)
        for code, increase in (on_table - baseline).items():
            if not fits(code, called) or current[code] + increase <= old[code]:
                continue
            missing = [
                t
                for t in own
                if t["code"] == code
                and 500 <= now - self.held_ms.get(t["id"], -1e6) <= 3500
            ]
            if len(missing) != 1:
                continue
            other = [t for t in own if t["code"] == code and t != missing[0]]
            if any(now - self.held_ms.get(t["id"], -1e6) > 450 for t in other):
                continue
            # This is a count adjustment, not a physical ID match.
            own.remove(missing[0])
            self.notes.append(
                {
                    "kind": "hand_to_meld_count",
                    "code": code,
                    "id": missing[0]["id"],
                    "frame": row["frame"],
                    "ms": now,
                }
            )
        return own
