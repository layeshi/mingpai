"""Review short river sightings before publishing an irreversible throw."""

from dataclasses import dataclass

from exposure import Exposure
from river import RiverGate


@dataclass
class Question:
    event: dict
    frame: int
    reason: str


class Settling(RiverGate):
    def __init__(self):
        super().__init__()
        self.links = Exposure()
        self.questions = {}
        self.backs = {}
        self.held = {}
        self.last = None
        self.notes = []
        self.decisions = {}

    def _sources(self, row):
        now = row["t_ms"]
        self.held = {c: ms for c, ms in self.held.items() if now - ms <= 4000}
        for t in row["tiles"]:
            if t["zone"] != "hand" or t.get("region_conflict"):
                continue
            if t["surface"] == "back":
                self.backs[t["seat"]] = now
            elif t["seat"] == 0 and t["code"]:
                self.held[t["code"]] = now

    def _screen(self, row):
        # Two consecutive local throws with no intervening player and no
        # matching tile in the observed hand can be a post-hand bonus flip.
        last = self.last
        now = row["t_ms"]
        if not last or last["seat"] != 0 or now - last["reported_ms"] > 3500:
            return
        from_hand = {
            e["id"]
            for e in row["changes"]
            if e.get("previous") == "hand" and e.get("zone") == "river"
        }
        for t in row["tiles"]:
            i = t["id"]
            if (
                t["zone"] != "river"
                or t["seat"] != 0
                or not t["code"]
                or t["code"] in self.held
                or i in from_hand
                or i in self.emitted
                or i in self.blocked
                or i in self.standing
                or i in self.pending
                or i in self.first
                or t.get("event_uncertain")
                or t.get("region_conflict")
            ):
                continue
            self.blocked[i] = "unconfirmed_source"
            self.notes.append(
                {
                    "reason": "unconfirmed_source",
                    "seat": 0,
                    "id": i,
                    "frame": row["frame"],
                    "code": t["code"],
                    "after_id": last["id"],
                }
            )

    def _resolve(self, row, t, question):
        """Keep one contradictory frame from cancelling a two-frame majority."""
        i = t["id"]
        now = row["t_ms"]
        q = list(self.reads.get(i, ()))[-3:]
        if (
            len(q) < 2
            or q[-1].ms != now
            or t["code"] != question.event["code"]
            or t.get("border")
            or t["state"] != "clear"
            or t.get("region_conflict")
        ):
            return False
        v = q[-1].votes
        side = max(range(4), key=v.__getitem__)
        agree = [r for r in q if r.votes[side] >= 0.88 and r.code == t["code"]]
        if v[side] < 0.88 or len(agree) < 2 or now - agree[0].ms < 90:
            return False
        if side != question.event["seat"] and q[-2].votes[side] < 0.88:
            return False
        if side and now - self.backs.get(side, -1e6) > 850 and len(agree) < 3:
            return False
        if side == 0 and question.event["seat"] != 0 and t["code"] not in self.held:
            return False
        if side in self.opened or i in self.blocked:
            return False
        # Landings still checks simultaneous flips, expiry and duplicates.
        event = dict(
            question.event,
            seat=side,
            basis="seat_review",
            proposal_frame=question.frame,
            proposal_seat=question.event["seat"],
            vote_frames=[r.frame for r in agree],
            review_reason=question.reason,
        )
        self.pending[i] = event
        t.update(
            seat=side,
            seat_score=round(sum(r.votes[side] for r in agree) / len(agree), 4),
            seat_rechecked=True,
        )
        for c in row["changes"]:
            if c["id"] == i:
                c["seat"] = side
        return True

    def _observe(self, row, scores):
        self._sources(row)
        self._screen(row)
        now = row["t_ms"]
        current = {t["id"]: t for t in row["tiles"]}
        for i, t in current.items():
            # Preserve the raw four-way river evidence, separately from a
            # smoothed seat assignment. Never publish private face hints.
            if t["zone"] == "river" and t["code"] and scores.get(i) is not None:
                t["river_scores"] = list(scores[i])
        proposals = {e["id"]: e for e in row["changes"] if e["kind"] == "discard"}
        before = {i: e.copy() for i, e in (self.pending | proposals).items()}
        ready = super()._observe(row, scores)
        for i, e in before.items():
            t = current.get(i)
            p = scores.get(i)
            if (
                not t
                or p is None
                or e["seat"] is None
                or t["zone"] != "river"
                or t["code"] != e["code"]
                or i in self.blocked
                or i in self.emitted
                or i in self.questions
            ):
                continue
            reason = None
            if p[e["seat"]] < 0.1 and max(p) > 0.90:
                reason = "seat_conflict"
            elif (
                e["seat"]
                and now - self.backs.get(e["seat"], -1e6) > 850
                and not t.get("inferred_link")
            ):
                reason = "seat_unseen"
            if reason:
                self.questions[i] = Question(e, row["frame"], reason)

        for i, question in list(self.questions.items()):
            if (
                now - question.event["t_ms"] > 950
                or i in self.blocked
                or i in self.emitted
            ):
                del self.questions[i]
                continue
            ready.pop(i, None)
            self.pending.pop(i, None)
            row["changes"] = [
                e for e in row["changes"] if e["kind"] != "discard" or e["id"] != i
            ]
            t = current.get(i)
            if not t or t["zone"] != "river":
                continue
            if (
                row["frame"] > question.frame
                and now - question.event["t_ms"] >= 160
                and self._resolve(row, t, question)
            ):
                del self.questions[i]
            else:
                t.update(
                    seat=None,
                    seat_score=None,
                    pending_landing=True,
                    seat_pending=question.reason,
                )
                self.notes.append(
                    {
                        "reason": question.reason,
                        "seat": question.event["seat"],
                        "id": i,
                        "count": 1,
                    }
                )

        # Only retire an isolated, disappeared candidate when the replacement
        # is independently visible twice and both originally belonged to us.
        for e in row["changes"]:
            if e["kind"] != "discard" or e["seat"] != 0:
                continue
            i = e["id"]
            prior = self.published.get((i, e["code"]))
            if not (prior == row["frame"] - 1 and i in ready and i not in self.blocked):
                continue
            for j, p in list(self.pending.items()):
                if (
                    p["seat"] == 0
                    and j != i
                    and j not in current
                    and p["code"] != e["code"]
                    and now - p["t_ms"] >= 250
                    and self.previous.get(j) is None
                    and self.published.get((j, p["code"]), row["frame"]) < prior
                ):
                    self.pending.pop(j)
                    self.decisions[i] = (j, self.published[j, p["code"]])
        return ready

    def process(self, row, motion, scores, hints):
        self.notes = []
        self.decisions = {}
        super().process(row, motion, scores, hints)
        row["reviews"].extend(self.notes)
        for e in row["changes"]:
            if e["kind"] != "discard":
                continue
            if e["id"] in self.decisions:
                e["superseded_id"], e["superseded_frame"] = self.decisions[e["id"]]
            if e.get("basis") == "seat_review" and e["proposal_seat"] != e["seat"]:
                e["t_ms"] = row["t_ms"]
            self.last = e.copy()
            self.questions.clear()
