"""Public meld observations. No unseen tile is added to complete a pattern."""

from collections import Counter, defaultdict, deque

from action_memory import PUBLIC_MS, Inventory, key
from opening import Opening, difference, possible_exchange


def public_face(t):
    return (
        t["zone"] == "meld"
        and t["seat"] is not None
        and t["surface"] == "face"
        and not t.get("event_uncertain")
        and not t.get("region_conflict")
        and t["state"] not in ("truncated", "carried", "private")
        and not t.get("border")
    )


class MeldVotes:
    """Allow gaps between consistent strong reads of a small exposed face."""

    def __init__(self):
        self.votes = {}

    def step(self, row, hints):
        now = row["t_ms"]
        self.votes = {k: v for k, v in self.votes.items() if now - v[-1][0] <= 1000}
        exposed = Counter(
            t["seat"]
            for t in row["tiles"]
            if t["zone"] == "hand"
            and t["surface"] == "face"
            and t["seat"] not in (None, 0)
        )
        for t in row["tiles"]:
            i = t["id"]
            if (
                not public_face(t)
                or exposed[t["seat"]] >= 4
                or t["zone_score"] < 0.80
                or t["seat_score"] < 0.9
            ):
                self.votes.pop(i, None)
                continue
            hint = hints.get(i)
            if t["code"]:
                hint = (t["code"], t["confidence"])
            if not hint or hint[1] < 0.70:
                continue
            history = self.votes.setdefault(i, deque(maxlen=12))
            while history and (
                now - history[0][0] > 1600 or history[0][1] != t["seat"]
            ):
                history.popleft()
            history.append((now, t["seat"], hint[0], hint[1]))
            if t["state"] != "small" or t["code"] or hint[1] < 0.82:
                continue
            good = [v for v in history if v[2] == hint[0] and v[3] >= 0.85]
            if (
                len(good) >= 2
                and len(good) > len(history) / 2
                and now - good[0][0] >= 90
                and max(v[3] for v in good) >= 0.94
            ):
                t.update(
                    code=hint[0],
                    confidence=hint[1],
                    multi_frame=True,
                    consistent_reads=len(good),
                )


class ClaimInventory(Inventory):
    """Separate leaving the river from naming each tile of the destination set."""

    def __init__(self):
        super().__init__()
        self.discard = None
        self.previous_meld = {}
        self.recent = {}
        self.claimed = {}
        self.opening = Opening()
        self.notes = []

    def _claims(self, row):
        now = row["t_ms"]
        for e in row["changes"]:
            if e["kind"] == "discard":
                self.discard = (e, now)
        meld = {
            t["id"]: t
            for t in row["tiles"]
            if public_face(t) and t["zone_score"] >= 0.78 and t["seat_score"] >= 0.85
        }
        if self.discard:
            play, reported = self.discard
            i = play["id"]
            t = meld.get(i)
            if now - reported > 3000:
                self.discard = None
            elif t and t["seat"] != play["seat"] and t["code"] in (play["code"], None):
                first = self.previous_meld.get(i)
                if (
                    first
                    and first["seat"] == t["seat"]
                    and first["code"] in (play["code"], None)
                ):
                    old = ("river", play["seat"], play["code"])
                    seq = self.public.get(old, [])
                    witness = next((v for v in seq if v["id"] == i), None)
                    if witness and now - witness["ms"] <= 3500:
                        remaining = [v for v in seq if v["id"] != i]
                        if remaining:
                            self.public[old] = remaining
                        else:
                            del self.public[old]
                        self.notes.append(
                            {
                                "kind": "river_to_meld",
                                "id": i,
                                "code": play["code"],
                                "source": play["seat"],
                                "seat": t["seat"],
                                "frame": row["frame"],
                                "origin_frame": witness["frame"],
                                "ms": now,
                            }
                        )
                        self.claimed[t["seat"]] = (now, play["code"])
                        # The only carried face is the prior public observation.
                        # Keep its original timestamp and require two destination frames.
                        moved = dict(
                            witness,
                            seat=t["seat"],
                            zone="meld",
                            move={
                                "source": witness["seat"],
                                "frame": row["frame"],
                                "ms": now,
                            },
                        )
                        self.public.setdefault(key(moved), []).append(moved)
                    self.discard = None
        self.previous_meld = meld

    def _public(self, entries, confirmed, row):
        now = row["t_ms"]
        self.public = {
            k: [e for e in seq if now - e["ms"] <= PUBLIC_MS]
            for k, seq in self.public.items()
        }
        self.public = {k: seq for k, seq in self.public.items() if seq}
        self._claims(row)
        areas = defaultdict(list)
        for t in row["tiles"]:
            if public_face(t) and t["zone_score"] >= 0.7:
                areas[t["seat"]].append(t)
        # Require a witnessed claim or a group of exposed tiles on that side.
        # In particular, isolated parts of a revealed hand are not a new set.
        eligible = {
            seat
            for seat, ts in areas.items()
            if len(ts) >= 3 or now - self.claimed.get(seat, (-1e6, None))[0] <= 8000
        }
        eligible.update(k[1] for k in self.public if k[0] == "meld")
        self.recent = {i: e for i, e in self.recent.items() if now - e["ms"] <= 1600}
        confirmed = confirmed.copy()
        confirmed.update(
            t["id"]
            for t in row["tiles"]
            if t.get("consistent_reads", 0) >= 2 or t.get("zoom_repeat")
        )
        fresh = []
        for e in entries:
            if e["zone"] != "meld":
                fresh.append(e)
                continue
            i = e["id"]
            prev = self.recent.get(i)
            if prev and key(prev) == key(e):
                confirmed.add(i)
            self.recent[i] = e
            if e["seat"] not in eligible:
                continue
            then, called = self.claimed.get(e["seat"], (-1e6, None))
            # A tile incompatible with the new claim can still be an older
            # confirmed pack. Do not create a new unrelated set from it.
            if now - then <= 8000 and key(e) not in self.public:
                code = e["code"]
                if code[0] != called[0] or abs(int(code[1]) - int(called[1])) > 2:
                    continue
            fresh.append(e)
        # Keep evidence from different frames together only if the corresponding
        # tracks are actually observed together, with no competing face.
        old = {
            e["id"]: e for k, seq in self.public.items() if k[0] == "meld" for e in seq
        }
        for seat, tiles in areas.items():
            for t in tiles:
                i = t["id"]
                if not t["code"] and i in old and old[i]["seat"] == seat:
                    fresh.append(old[i])
                    confirmed.add(i)
        return super()._public(fresh, confirmed, row)

    def _own(self, entries, confirmed, public, row):
        held = [t for t in entries if t["zone"] == "hand"]
        update = self.opening.step(row, held, self.hand, public)
        if update:
            self.notes.append(update)
            if update["kind"] == "hand_unsettled":
                self.hand = []
                self.hand_time = None
                self.snapshot = None
            else:
                confirmed = confirmed | {t["id"] for t in held}
        if self.opening.waiting is not None and len(held) < 13:
            # Keep only the legible part of a hand that is returning into view.
            # A partial row must never certify a completed exchange.
            confirmed = confirmed | {
                t["id"]
                for t in row["tiles"]
                if t["zone"] == "hand"
                and t["seat"] == 0
                and t["state"] == "clear"
                and not t.get("border")
                and (t.get("confidence") or 0) >= 0.98
                and t["zone_score"] >= 0.93
                and t["seat_score"] >= 0.95
            }
        own = super()._own(entries, confirmed, public, row)
        if self.opening.waiting is not None and self.hand_time == row["t_ms"]:
            removed, added = difference(self.opening.waiting, own)
            if possible_exchange(removed, added):
                self.notes.append(
                    {
                        "kind": "hand_replaced",
                        "frame": row["frame"],
                        "ms": row["t_ms"],
                        "removed": list(removed),
                        "added": list(added),
                    }
                )
            self.opening.waiting = None
        return own

    def step(self, row):
        self.notes = []
        state = super().step(row)
        state["updates"] = self.notes
        state["hand_pending"] = self.opening.waiting is not None
        return state
