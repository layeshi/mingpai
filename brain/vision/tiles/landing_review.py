"""A pending hand departure has no published event until a landing is verified."""

from action_memory import evidence
from clear_spot import ClearSpot
from flow import Flow
from river_map import project, view
from river_review import RiverReview
from river_stay import strong


class LandingFlow(Flow):
    review = None

    def _resolve(self, result, now, hints):
        # Do not let a tentative proposal consume both the pending hand
        # track and its replacement. Keep normal duplicate protection for
        # actual announcements and for simultaneous or unrelated additions.
        plays = [e for e in result["changes"] if e["kind"] == "discard"]
        if self.review and len(plays) == 1 and plays[0]["seat"] == 0:
            play = plays[0]
            code, i = play["code"], play["id"]
            old = self.review.outbound.get(code)
            prior = self.review.history.get(i)
            if (
                old
                and prior
                and i not in self.ambiguous
                and old["id"] != i
                and self.reports.get((0, code)) == old["ms"]
                and 180 <= now - old["ms"] <= 1500
                and self.review.unpublished(old)
                and all(t["id"] != old["id"] for t in result["tiles"])
                and prior[0]["seat"] == 0
                and prior[0]["code"] == code
                and strong(prior[0])
                and prior[0]["seen"] <= 2
                and 90 <= now - prior[1] <= 450
            ):
                t = next((t for t in result["tiles"] if t["id"] == i), None)
                if (
                    t
                    and t["zone"] == "river"
                    and t["seat"] == 0
                    and t["code"] == code
                    and not t.get("region_conflict")
                ):
                    # Leave delivery to the normal evidence gate below. The
                    # original proposal is still pending during this frame.
                    result["changes"].remove(play)
                    t["landing_retry"] = old.copy()
        super()._resolve(result, now, hints)


class LandingReview(RiverReview):
    def __init__(self):
        super().__init__()
        self.backs = {}
        self.edge = {}
        self.shifts = {}
        self.previous = {}
        self.spots = ClearSpot()
        self.last_seat = {}

    def unpublished(self, old):
        return old["id"] not in self.announced and (
            not self.last or self.last["reported_ms"] < old["ms"]
        )

    def align(self, row, links):
        """Keep a stationary discard's label at its measured table location.

        A new track at the old location can mean that the tracker followed a
        passing copy instead. Require two independent earlier projections and
        both visible copies. This changes the current frame onward only.
        """
        if row["reset"] or row["reviews"] or row["changes"]:
            return
        now = row["t_ms"]
        choices = []
        for t in row["tiles"]:
            i = t["id"]
            old = self.last_seat.get(i)
            if not (
                i in self.announced
                and old
                and old["seat"] != 0
                and t["seat"] == 0
                and strong(t)
                and old["code"] == t["code"]
                and 90 <= now - old["ms"] <= 1600
                and i not in self.map.moved
                and t.get("old_id") is None
                and not t.get("pending_landing")
            ):
                continue
            others = [
                q
                for q in row["tiles"]
                if q["seat"] == old["seat"] and q["code"] == old["code"] and strong(q)
            ]
            if len(others) != 1:
                continue
            other = others[0]
            j = other["id"]
            if (
                j in self.seen
                or j in self.announced
                or other["seen"] != 1
                or other.get("old_id") is not None
            ):
                continue
            end = view(row)
            evidence_frames = []
            for prior in reversed(self.map.views):
                if now - prior.ms > 1800:
                    break
                if i not in prior.cells or prior.cells[i][:2] != (
                    old["code"],
                    old["seat"],
                ):
                    continue
                if evidence_frames and evidence_frames[-1]["ms"] - prior.ms < 150:
                    continue
                near = project(prior, i, end, j)
                if not near or project(prior, i, end, i):
                    break
                evidence_frames.append({"frame": prior.frame, "ms": prior.ms, **near})
                if len(evidence_frames) == 2:
                    choices.append((i, j, old, evidence_frames, t, other))
                    break
        if len(choices) != 1:
            return
        i, j, old, refs, t, other = choices[0]
        links._rename(row, i, j, True)
        t["river_relabel"] = {"previous_id": i, "origin": old, "references": refs}
        other["river_relabel"] = {"previous_id": j, "restored": True}
        self.shifts[j] = old

    def step(self, row):
        super().step(row)
        now = row["t_ms"]
        self.backs = {i: t for i, t in self.backs.items() if now - t["ms"] <= 1600}
        self.edge = {i: t for i, t in self.edge.items() if now - t["ms"] <= 900}
        self.shifts = {i: t for i, t in self.shifts.items() if now - t["ms"] <= 2200}
        for t in row["tiles"]:
            i = t["id"]
            if t["zone"] == "wall" and t["surface"] == "back":
                self.backs[i] = evidence(t, row)
            if t["zone"] == "river" and t["state"] == "truncated" and not t["code"]:
                self.edge[i] = evidence(t, row)
            if strong(t):
                before = self.last_seat.get(i)
                if (
                    before
                    and before["seat"] != t["seat"]
                    and before["code"] == t["code"]
                    and now - before["ms"] <= 1600
                ):
                    self.shifts[i] = before
                self.last_seat[i] = evidence(t, row)
        self.last_seat = {
            i: t for i, t in self.last_seat.items() if now - t["ms"] <= 2400
        }
        self.spots.record(row)
        self.previous = {
            t["id"]: (t.copy(), now, row["frame"])
            for t in row["tiles"]
            if t["zone"] == "river"
        }

    def _split(self, t, row):
        i, c = t["id"], t["code"]
        prior = self.shifts.get(i)
        if not prior or prior["seat"] == 0 or t["seat"] != 0 or prior["code"] != c:
            return None
        ids = {a["id"] for a in row["tiles"] if a["zone"] == "hand" and a["seat"] == 0}
        held = [
            v
            for n, v in self.held.items()
            if v["code"] == c and n not in ids and 300 <= row["t_ms"] - v["ms"] <= 2400
        ]
        other = [
            u
            for u in row["tiles"]
            if u["id"] != i
            and u["seat"] == prior["seat"]
            and u["code"] == c
            and strong(u)
        ]
        if len(held) != 1 or len(other) != 1:
            return None
        companion = other[0]
        start = self.previous.get(i)
        if (
            not start
            or not start[0].get("river_relabel")
            or companion["id"] != prior["id"]
        ):
            return None
        prev = self.previous.get(companion["id"])
        if (
            not prev
            or not strong(prev[0])
            or prev[0]["code"] != c
            or prev[0]["seat"] != prior["seat"]
            or prev[0]["seen"] > 2
        ):
            return None
        return {
            "basis": "separate_copies",
            "origin": held[0],
            "former": prior,
            "sibling": evidence(companion, row),
        }

    def _additional(self, row, t, first, at):
        s, c, i = t["seat"], t["code"], t["id"]
        now = row["t_ms"]
        if (
            not self.last
            or self.last["seat"] == s
            or now - self.last["reported_ms"] < 2900
            or t.get("pending_landing")
            or first.get("pending_landing")
            or any(
                u["id"] != i
                and u["zone"] == "river"
                and u["seat"] == s
                and u["seen"] <= 2
                for u in row["tiles"]
            )
        ):
            return None
        if i in self.shifts:
            return self._split(t, row)
        if self.shown.get((s, c)) != i or self.seen.get(i) != row["frame"] - 1:
            return None
        if s == 0:
            edge = self.edge.get(i)
            if (
                edge
                and edge["seat"] == 0
                and first["seen"] == 2
                and 90 <= at - edge["ms"] <= 450
                and strong(t)
                and strong(first)
            ):
                held = [
                    a
                    for a in self.held.values()
                    if a["code"] == c and 300 <= now - a["ms"] <= 2500
                ]
                if len(held) == 1 and not any(
                    v["id"] == held[0]["id"] and v["zone"] == "hand"
                    for v in row["tiles"]
                ):
                    return {
                        "basis": "edge_landing",
                        "origin": held[0],
                        "edge_frame": edge["frame"],
                    }
            return None
        # A masked river landing may inherit a former wall number. This
        # corroborates an occlusion, not the identity or face of a wall back.
        hidden = self.hidden.get(i)
        back = self.backs.get(i)
        if (
            hidden
            and back
            and hidden["seat"] == s
            and back["ms"] < hidden["ms"] < at
            and 90 <= at - hidden["ms"] <= 500
            and now - back["ms"] <= 1400
            and sum(
                v["zone"] == "hand" and v["surface"] == "back" and v["seat"] == s
                for v in row["tiles"]
            )
            >= 3
        ):
            return {
                "basis": "covered_arrival",
                "mask_frame": hidden["frame"],
                "back_frame": back["frame"],
            }
        if (
            first["seen"] == 1
            and strong(t)
            and strong(first)
            and sum(
                u["zone"] == "hand" and u["surface"] == "back" and u["seat"] == s
                for u in row["tiles"]
            )
            >= 3
        ):
            empty = self.spots.check(row, i)
            if empty:
                return {"basis": "clear_spot", "empty_views": empty}
        return None

    def _recover(self, row):
        super()._recover(row)
        now = row["t_ms"]
        if row["reviews"] or any(e["kind"] == "discard" for e in row["changes"]):
            return
        choices = []
        for t in row["tiles"]:
            i = t["id"]
            if i in self.announced or i in self.withheld or not strong(t, 0.85):
                continue
            prev = self.history.get(i)
            if not prev:
                continue
            first, at, f = prev
            if (
                not 90 <= now - at <= 450
                or first["code"] != t["code"]
                or first["seat"] != t["seat"]
                or not strong(first, 0.85)
                or (self.seen.get(i) != f and i not in self.shifts)
            ):
                continue
            s, c = t["seat"], t["code"]
            proof = None
            departure = t.get("landing_retry")
            if (
                departure
                and s == 0
                and i not in self.announced
                and self.unpublished(departure)
            ):
                proof = {"basis": "retried_landing", "departure": departure}
            else:
                proof = self._additional(row, t, first, at)
            if proof:
                choices.append(
                    dict(
                        id=i,
                        code=c,
                        seat=s,
                        kind="discard",
                        t_ms=now,
                        reported_ms=now,
                        support_frame=f,
                        **proof,
                    )
                )
        if len(choices) == 1:
            row["changes"].append(choices[0])
