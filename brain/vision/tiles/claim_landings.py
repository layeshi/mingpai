"""Recover short public landings with additional causal evidence, never by turn order alone."""

from collections import Counter

from live_review import StreamSettling


class ClaimLandings(StreamSettling):
    def __init__(self):
        super().__init__()
        self.claim = None
        self.known = {}
        self.proof = {}

    def remember(self, updates):
        for note in updates:
            if note["kind"] == "river_to_meld":
                self.claim = note.copy()

    def _preceding(self, row, t, first):
        """A single unstable reading at a formerly vacant spot can change ID."""
        earlier = None
        cleared = []
        masked = False
        for ms, old, d in self.trail.nearby(t, row["size"][0]):
            if ms >= first:
                if old["id"] != t["id"] or d > 0.38:
                    return None
                continue
            if earlier is None:
                if (
                    d > 0.35
                    or old["zone"] != "river"
                    or old["seat"] != t["seat"]
                    or not old["code"]
                    or old["code"] == t["code"]
                    or old["seen"] > 3
                    or old["id"] in self.emitted
                    or old.get("event_uncertain")
                    or first - ms > 450
                ):
                    return None
                earlier = old["id"]
            elif d < 0.65:
                if (
                    old["id"] != earlier
                    or old["code"]
                    or old["state"] not in ("carried", "occluded", "uncertain")
                ):
                    return None
                masked = True
            else:
                cleared.append(ms)
                if len(cleared) >= 3 and cleared[0] - ms >= 180:
                    return earlier if masked else None
        return None

    def _observe(self, row, scores):
        ready = super()._observe(row, scores)
        now = row["t_ms"]
        self.proof = {}
        self.known = {k: v for k, v in self.known.items() if now - v < 30000}
        if (
            ready
            or now - self.recent_play <= 1000
            or any(e["kind"] == "discard" for e in row["changes"])
        ):
            return ready
        backs = Counter(
            t["seat"]
            for t in row["tiles"]
            if t["zone"] == "hand" and t["surface"] == "back"
        )
        for t in row["tiles"]:
            i = t["id"]
            seat = t["seat"]
            q = self.reads.get(i)
            if (
                seat not in (1, 2, 3)
                or t["zone"] != "river"
                or t["state"] != "clear"
                or not t["code"]
                or t.get("border")
                or t.get("region_conflict")
                or t.get("event_uncertain")
                or t.get("inferred_link")
                or i in self.pending
                or i in self.blocked
                or i in self.emitted
                or seat in self.opened
                or backs[seat] < 3
                or t["seen"] > 4
                or (seat, t["code"]) in self.known
                or not q
                or len(q) != 2
                or q[-1].ms != now
                or not 90 <= now - q[0].ms <= 450
                or (t.get("confidence") or 0) < 0.93
                or min(a.votes[seat] for a in q) < 0.91
            ):
                continue
            first = q[0]
            proof = None
            if (
                self.claim
                and self.claim["seat"] == seat
                and self.last
                and self.last["id"] == self.claim["id"]
                and 350 <= first.ms - self.claim["ms"] <= 6000
                and t["seen"] == 2
            ):
                # A pan can hide the landing. Do not re-announce an old
                # same-name river face that just came back into view.
                near = list(self.trail.nearby(t, row["size"][0]))
                if len(near) == 1 and near[0][1]["id"] == i and near[0][2] < 0.30:
                    proof = {
                        "basis": "after_claim",
                        "claim_frame": self.claim["frame"],
                        "claim_id": self.claim["id"],
                    }
            if not proof:
                old = self._preceding(row, t, first.ms)
                if old is not None and all(u["id"] != old for u in row["tiles"]):
                    proof = {"basis": "interrupted_landing", "prior_id": old}
            if proof:
                ready[i] = (t, min(a.votes[seat] for a in q), first.frame)
                self.proof[i] = proof
        return ready

    def process(self, row, motion, scores, hints):
        super().process(row, motion, scores, hints)
        for t in row["tiles"]:
            if t["zone"] == "river" and t["code"] and t["seat"] is not None:
                key = t["seat"], t["code"]
                if (
                    t["id"] in self.emitted
                    or self.previous.get(t["id"]) == key
                    and t["id"] in self.standing
                ):
                    self.known[key] = row["t_ms"]
        for e in row["changes"]:
            if e["kind"] == "discard":
                if e.get("basis") == "observed_vacancy" and e["id"] in self.proof:
                    e.update(self.proof[e["id"]])
                self.claim = None
