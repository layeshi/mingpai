"""Causal V15B review of river locations and their links to earlier public events."""

from collections import deque

from action_memory import evidence, key, readable
from clear_spot import plane, vacant
from returning import Recent
from river_stay import strong
from tracking import snapshot
from transfer_window import TransferInventory


class Review:
    def __init__(self):
        self.inventory = TransferInventory()
        self.past = deque(maxlen=12)
        self.last = None
        self.confirmed = {}
        self.hands = {}
        self.known = {}
        self.blocked = {}
        self.waiting = {}
        self.previous = {}
        self.readings = {}
        self.returned = {}
        self.history = {}
        self.recent = Recent()

    def _returning(self, row):
        # An action can be uncertain while its location is independently
        # known. Demand repeated fresh face evidence and an earlier throw.
        now = row["t_ms"]
        current = {}
        self.returned = {i: z for i, z in self.returned.items() if now - z[1] < 4000}
        visible = {t["id"] for t in row["tiles"]}
        for t in row["tiles"]:
            scores = t.get("river_scores")
            if (
                not scores
                or not t.get("event_uncertain")
                or t.get("region_conflict")
                or t.get("old_id") is not None
                or t["surface"] != "face"
                or not t["code"]
                or t["state"] != "clear"
                or t.get("border")
                or t["zone"] not in ("unknown", "river")
                or (t.get("confidence") or 0) < 0.95
                or max(scores) < 0.95
                or t.get("review_reason") not in ("multiple", "unconfirmed_source")
            ):
                continue
            seat = scores.index(max(scores))
            if t["seat"] not in (None, seat):
                continue
            k = ("river", seat, t["code"])
            i = t["id"]
            latched = self.returned.get(i)
            if latched and key(latched[0]) != k:
                self.returned.pop(i)
                latched = None
            old = latched[0] if latched else self.known.get(k)
            if not old or not latched and not 1200 < now - old["ms"] < 30000:
                continue
            if not latched and i != old["id"] and old["id"] in visible:
                continue
            prev = self.readings.get(i)
            current[i] = (k, now, row["frame"])
            if (
                not latched
                and t.get("review_reason") == "unconfirmed_source"
                and not any(
                    a["id"] != i and key(a) == k and strong(a, 0.85)
                    for a in row["tiles"]
                )
            ):
                continue
            if not latched and (
                not prev or prev[0] != k or not 80 <= now - prev[1] <= 450
            ):
                continue
            if not self.inventory.public.get(k):
                continue
            self.returned[i] = (old, now, row["frame"])
            t.update(
                zone="river",
                seat=seat,
                zone_score=scores[seat],
                seat_score=scores[seat],
                renewed_read={
                    "origin": old,
                    "previous_frame": (latched or prev)[2],
                    "previous_zone": t["zone"],
                    "previous_review": t.get("review_reason"),
                },
            )
            t.pop("event_uncertain", None)
            t.pop("review_reason", None)
        for t in row["tiles"]:
            if t["id"] not in self.returned or not t.get("event_uncertain"):
                continue
            if (
                t["zone"] not in ("unknown", "river")
                or t.get("old_id") is not None
                or t["code"] not in (None, self.returned[t["id"]][0]["code"])
                or t["seat"] not in (None, self.returned[t["id"]][0]["seat"])
            ):
                self.returned.pop(t["id"])
                continue
            # Discard ambiguity is separate from the last reliable location.
            # Preserve the timestamp, but never turn this frame into a read.
            if t.get("review_reason") in ("multiple", "unconfirmed_source"):
                t["action_pending"] = t.pop("event_uncertain")
                t["region_conflict"] = True
        self.readings = current

    def _candidate(self, row):
        if (
            row["reviews"]
            or not self.last
            or row["t_ms"] - self.last["reported_ms"] < 2500
        ):
            return None
        now = row["t_ms"]
        present = {t["id"] for t in row["tiles"]}
        choices = []
        inc = self.recent.increase(row, self.confirmed, self.inventory.public)
        if inc and inc["id"] not in self.blocked:
            choices.append(inc)
        for t in row["tiles"]:
            i = t["id"]
            if (
                not strong(t)
                or i in self.confirmed
                or i in self.blocked
                or t.get("pending_landing")
                or t.get("renewed_read")
                or t.get("old_id") is not None
            ):
                continue
            prev = self.previous.get(i)
            if (
                not prev
                or not strong(prev[0])
                or key(t) != key(prev[0])
                or not 80 <= now - prev[1] <= 450
            ):
                continue
            first = self.history.get(i)
            if first != prev[2]:
                continue
            old = [
                v
                for v in self.hands.values()
                if v["code"] == t["code"]
                and 250 <= now - v["ms"] <= 2400
                and v["id"] not in present
            ]
            if self.inventory.public.get(key(t)) or key(t) in self.known:
                continue
            if any(
                v["id"] != i and v["code"] == t["code"] and v["zone"] == "river"
                for v in row["tiles"]
            ):
                continue
            if any(
                v["zone"] == "river" and v["id"] != i and v["seen"] <= 2 and v["code"]
                for v in row["tiles"]
            ):
                continue
            extra = self.recent.landing(row, t, prev[0], old)
            if extra:
                choices.append(
                    dict(
                        kind="discard",
                        seat=t["seat"],
                        id=i,
                        code=t["code"],
                        support_frame=prev[2],
                        t_ms=now,
                        reported_ms=now,
                        **extra,
                    )
                )
                continue
            if t["seat"] or len(old) != 1:
                continue
            before = self.past[-1]
            end = plane(row)
            empty = [
                q.frame
                for q in self.past
                if 90 <= before.ms - q.ms <= 1450
                and vacant(q, before, i)
                and vacant(q, end, i)
            ]
            if len(empty) >= 2:
                choices.append(
                    {
                        "kind": "discard",
                        "seat": 0,
                        "id": i,
                        "code": t["code"],
                        "basis": "released_copy",
                        "support_frame": prev[2],
                        "origin": old[0],
                        "empty_frames": empty,
                        "t_ms": now,
                        "reported_ms": now,
                    }
                )
        return choices[0] if len(choices) == 1 else None

    def _review(self, row):
        now = row["t_ms"]
        tiles = {t["id"]: t for t in row["tiles"]}
        plays = [e for e in row["changes"] if e["kind"] == "discard"]
        if plays:
            self.waiting.clear()
        for e in plays:
            i = e["id"]
            s = e["seat"]
            t = tiles[i]
            votes = t.get("river_scores")
            if not votes:
                continue
            # A transfer still in progress can generate a weak second
            # observation of the same glyph on the receiving side.
            if (
                self.last
                and self.last["code"] == e["code"]
                and self.last["seat"] != s
                and 250 <= now - self.last["reported_ms"] <= 2500
                and t["zone_score"] < 0.7
                and votes[s] < 0.18
                and self.last["id"] not in tiles
            ):
                row["changes"].remove(e)
                t["event_uncertain"] = True
                self.blocked[i] = now
                row["reviews"].append(
                    {
                        "reason": "possible_take",
                        "id": i,
                        "seat": s,
                        "code": t["code"],
                        "frame": row["frame"],
                        "prior": self.last,
                    }
                )
                continue
            if (
                s == 0
                and e.get("basis") == "short_landing"
                and votes[s] < 0.82
                and i not in self.hands
                and t["seen"] <= 6
                and not any(h["code"] == e["code"] for h in self.hands.values())
            ):
                self.waiting[i] = {"play": e, "frame": row["frame"], "agree": []}
                row["changes"].remove(e)
        for i, question in list(self.waiting.items()):
            e = question["play"]
            if now - e["reported_ms"] > 800:
                self.waiting.pop(i)
                continue
            t = tiles.get(i)
            if (
                not t
                or t["zone"] != "river"
                or t["code"] != e["code"]
                or t["state"] != "clear"
            ):
                question["agree"].clear()
                continue
            scores = t.get("river_scores")
            if scores and max(scores) >= 0.92 and not t.get("border"):
                question["agree"].append((row["frame"], scores.index(max(scores))))
            else:
                question["agree"].clear()
            q = question["agree"]
            if len(q) >= 2 and q[-1][1] == q[-2][1]:
                s = q[-1][1]
                t.update(seat=s, seat_score=scores[s], seat_rechecked=True)
                t.pop("pending_landing", None)
                t.pop("event_uncertain", None)
                row["changes"].append(
                    dict(
                        e,
                        seat=s,
                        basis="seat_after_turn",
                        t_ms=now,
                        reported_ms=now,
                        proposal_frame=question["frame"],
                        proposal_seat=e["seat"],
                        vote_frames=[v[0] for v in q[-2:]],
                    )
                )
                self.waiting.pop(i)
            else:
                t["pending_landing"] = True
                t["event_uncertain"] = True
                row["reviews"].append(
                    {"reason": "seat_conflict", "id": i, "seat": e["seat"], "count": 1}
                )
        if not plays and not self.waiting:
            extra = self._candidate(row)
            if extra:
                row["changes"].append(extra)
        for e in row["changes"]:
            if e["kind"] == "discard":
                self.confirmed[e["id"]] = now
                self.last = dict(e, frame=row["frame"])

    def step(self, source):
        if source["reset"]:
            self.__init__()
        now = source["t_ms"]
        row = dict(
            source,
            tiles=[t.copy() for t in source["tiles"]],
            changes=list(source["changes"]),
            reviews=list(source["reviews"]),
        )
        self.hands = {i: v for i, v in self.hands.items() if now - v["ms"] < 3500}
        self.blocked = {i: t for i, t in self.blocked.items() if now - t < 8000}
        self._returning(row)
        self.recent.check(row, self.last)
        self._review(row)
        self.recent.save(row)
        row["groups"] = snapshot(row["tiles"])
        memory = row["memory"] = self.inventory.step(row)
        for t in row["tiles"]:
            if not readable(t):
                continue
            if t["zone"] == "hand" and t["state"] == "clear" and not t.get("border"):
                self.hands[t["id"]] = evidence(t, row)
            if t["zone"] == "river":
                self.history.setdefault(t["id"], row["frame"])
                if strong(t) and t["id"] in self.confirmed:
                    self.known[key(t)] = evidence(t, row)
        for u in memory["updates"]:
            if u["kind"] == "river_to_meld":
                self.known.pop(("river", u["source"], u["code"]), None)
            if u["kind"] in ("river_taken", "source_vacated", "group_arrival"):
                self.known.pop(key(u["removed"]), None)
        self.previous = {
            t["id"]: (t, now, row["frame"])
            for t in row["tiles"]
            if t["zone"] == "river"
        }
        self.past.append(plane(row))
        return row
