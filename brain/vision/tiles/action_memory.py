"""Causal inventory of personally observed and public tiles, separate from the visible snapshot."""

from collections import Counter, defaultdict

HAND_MS = 20000
PUBLIC_MS = 30000


def readable(t):
    return (
        t["surface"] == "face"
        and t["code"] is not None
        and t["seat"] is not None
        and (t["zone"] in ("river", "meld") or t["zone"] == "hand" and t["seat"] == 0)
        and not (t.get("event_uncertain") or t.get("region_conflict"))
    )


def evidence(t, row):
    return {
        "id": t["id"],
        "code": t["code"],
        "zone": t["zone"],
        "seat": t["seat"],
        "ms": row["t_ms"],
        "frame": row["frame"],
    }


def key(t):
    return (t["zone"], t["seat"], t["code"])


class Inventory:
    def __init__(self):
        self.hand = []
        self.public = {}
        self.previous = {}
        self.hand_time = None
        self.meld_count = 0
        self.snapshot = None

    def _public(self, entries, confirmed, row):
        now = row["t_ms"]
        rejected = {t["id"] for t in row["tiles"] if t.get("event_uncertain")}
        self.public = {
            k: seq for k, seq in self.public.items() if now - seq[0]["ms"] <= PUBLIC_MS
        }
        for k in list(self.public):
            self.public[k] = [a for a in self.public[k] if a["id"] not in rejected]
            if not self.public[k]:
                del self.public[k]
        groups = defaultdict(list)
        for t in entries:
            if t["zone"] != "hand":
                groups[key(t)].append(t)
        plays = {e["id"] for e in row["changes"] if e["kind"] == "discard"}
        # Compare multiplicities, never add a reacquired track to the old count.
        for k, seq in groups.items():
            good = [t for t in seq if t["id"] in confirmed or t["id"] in plays]
            if not good:
                continue
            if k[0] == "meld":
                # A claimed tile was counted once in the river. Only remove its
                # previous entry when the very same track arrives in a meld.
                for t in good:
                    for where in list(self.public):
                        if where[0] != "river" or where[2] != t["code"]:
                            continue
                        keep = [a for a in self.public[where] if a["id"] != t["id"]]
                        if keep:
                            self.public[where] = keep
                        else:
                            del self.public[where]
            if len(good) >= len(self.public.get(k, [])):
                self.public[k] = good
        # Retain at most one supported location for each identifier.
        occupied = set()
        public = []
        for k in sorted(
            self.public,
            key=lambda k: (self.public[k][0]["ms"], k[0] == "meld"),
            reverse=True,
        ):
            retained = [t for t in self.public[k] if t["id"] not in occupied]
            if not retained:
                del self.public[k]
                continue
            self.public[k] = retained
            public.extend(retained)
            occupied.update(t["id"] for t in retained)
        return public

    def _own(self, entries, confirmed, public, row):
        now = row["t_ms"]
        if self.hand_time is not None and now - self.hand_time > HAND_MS:
            self.hand = []
            self.hand_time = None
        held = [t for t in entries if t["zone"] == "hand"]
        visible = [t for t in row["tiles"] if t["zone"] == "hand" and t["seat"] == 0]
        packs = sum(
            min(3, n)
            for n in Counter(
                t["code"] for t in public if t["zone"] == "meld" and t["seat"] == 0
            ).values()
        )
        self.meld_count = max(self.meld_count, min(4, packs // 3))
        base = 13 - 3 * self.meld_count
        codes = Counter(t["code"] for t in held)
        plausible = (
            len(held) in (base, base + 1)
            and len(held) == len(visible)
            and max(codes.values(), default=0) <= 4
        )
        if plausible and (
            self.snapshot == codes or all(t["id"] in confirmed for t in held)
        ):
            self.hand = held
            self.hand_time = now
        self.snapshot = codes if plausible else None
        if self.hand_time is None:
            self.hand = [t for t in held if t["id"] in confirmed]
        # Only subtract a witnessed departure from a pre-discard hand. No
        # new tile is invented when the player looked away during a draw.
        for e in row["changes"]:
            if e["kind"] == "discard" and e["seat"] == 0 and len(self.hand) == base + 1:
                choices = [t for t in self.hand if t["code"] == e["code"]]
                if choices:
                    self.hand.remove(
                        next((t for t in choices if t["id"] == e["id"]), choices[0])
                    )
        ids = {t["id"] for t in public}
        self.hand = [t for t in self.hand if t["id"] not in ids]
        return self.hand

    def step(self, row):
        if row["reset"]:
            self.__init__()
        entries = [evidence(t, row) for t in row["tiles"] if readable(t)]
        confirmed = {t["id"] for t in entries if self.previous.get(t["id"]) == key(t)}
        self.previous = {t["id"]: key(t) for t in entries}
        public = self._public(entries, confirmed, row)
        own = self._own(entries, confirmed, public, row)
        items = public + own
        counts = Counter(t["code"] for t in items)
        return {
            "items": items,
            "stale": sum(t["ms"] < row["t_ms"] for t in items),
            "pending": len(entries) - len(confirmed),
            "conflict": any(n > 4 for n in counts.values()),
            "completeness": "unknown",
        }
