"""Location evidence for a public discard that is no longer present."""

from collections import deque
from dataclasses import dataclass, field

from action_memory import evidence, key, readable
from clear_spot import Plane, plane, vacant
from melds import public_face
from river_map import project, view


@dataclass
class Pending:
    source: dict
    before: Plane
    existing: set
    old_seats: set
    empty: list = field(default_factory=list)
    arrivals: dict = field(default_factory=dict)
    masked: int | None = None


class Departure:
    """Track only the last play. Lost IDs and elapsed time alone prove nothing."""

    def __init__(self):
        self.pending = None
        self.recent = {}

    def step(self, row, public):
        now = row["t_ms"]
        self.recent = {k: v for k, v in self.recent.items() if now - v <= 12000}
        plays = [e for e in row["changes"] if e["kind"] == "discard"]
        if plays:
            self.pending = None
            if len(plays) == 1:
                event = plays[0]
                location = plane(row)
                i = event["id"]
                source = next(
                    (
                        v
                        for v in public
                        if v["id"] == i
                        and key(v) == ("river", event["seat"], event["code"])
                    ),
                    None,
                )
                if source and i in location.points:
                    old = {s for s, c in self.recent if c == source["code"]}
                    old.update(
                        v["seat"]
                        for v in public
                        if v["zone"] == "meld" and v["code"] == source["code"]
                    )
                    self.pending = Pending(
                        source,
                        location,
                        {
                            v["id"]
                            for v in public
                            if key(v) == key(source) and v["id"] != i
                        },
                        old,
                    )
        result = self.check(row, public) if self.pending and not plays else None
        for t in row["tiles"]:
            if public_face(t) and readable(t):
                self.recent[t["seat"], t["code"]] = now
        return result

    def check(self, row, public):
        pending = self.pending
        a = pending.source
        now, i = row["t_ms"], a["id"]
        src = next((v for v in public if v["id"] == i and key(v) == key(a)), None)
        if not src or now - a["ms"] > 6300:
            self.pending = None
            return None
        same = [
            t
            for t in row["tiles"]
            if readable(t) and key(t) == key(a) and t["id"] not in pending.existing
        ]
        if same:
            pending.empty.clear()
            pending.arrivals.clear()
            pending.masked = None
            if any(t["id"] != i for t in same):
                self.pending = None
            return None
        same_id = next(
            (t for t in row["tiles"] if t["zone"] == "river" and t["id"] == i), None
        )
        if same_id:
            if (
                same_id["seat"] == a["seat"]
                and not same_id["code"]
                and same_id["state"] in ("occluded", "uncertain")
            ):
                pending.masked = row["frame"]
            return None
        if len(pending.empty) < 3 and now - src["ms"] >= 180:
            gap = vacant(plane(row), pending.before, i)
            if gap and (not pending.empty or now - pending.empty[-1]["ms"] >= 100):
                pending.empty.append(dict(gap, ms=now))
        for t in row["tiles"]:
            s = t["seat"]
            # A local claim must also reconcile the hand. Leave it to
            # MoveInventory's complete pack and departure checks.
            if (
                not s
                or not public_face(t)
                or not readable(t)
                or s == a["seat"]
                or t["code"] != a["code"]
                or t["seat_score"] < 0.86
                or t["zone_score"] < 0.55
                or (t.get("confidence") or 0) < 0.90
                or s in pending.old_seats
            ):
                continue
            dest = pending.arrivals.setdefault(s, [])
            if len(dest) < 20:
                dest.append(dict(evidence(t, row), reads=t.get("consistent_reads", 1)))
        if len(pending.arrivals) != 1:
            return None
        seat, arrivals = next(iter(pending.arrivals.items()))
        readings = {q["frame"] for q in arrivals}
        paired = len(readings) >= 2 and arrivals[-1]["ms"] - arrivals[0]["ms"] >= 90
        repeated = any(v["reads"] >= 2 for v in arrivals)
        # A sparse early table may lack enough landmarks for a homography.
        # Require the original face to be covered and two distinct, newly
        # exposed copies to be visible side by side at the receiving seat.
        simultaneous = any(
            len({v["id"] for v in arrivals if v["frame"] == f}) >= 2 for f in readings
        )
        if len(pending.empty) >= 2 and (paired or repeated):
            basis = "empty_source"
        elif (
            pending.masked is not None
            and paired
            and simultaneous
            and len(readings) >= 3
        ):
            basis = "exposed_pair"
        else:
            return None
        if any(
            v["zone"] == "river"
            and key(v) == key(src)
            and v["id"] not in pending.existing | {i}
            for v in public
        ):
            return None
        self.pending = None
        return {
            "removed": src,
            "origin": a,
            "seat": seat,
            "basis": basis,
            "vacancy": pending.empty,
            "mask_frame": pending.masked,
            "arrivals": arrivals,
        }


class AnchoredReadings:
    """Reject a new, different reading of an occupied, witnessed river slot."""

    def __init__(self):
        self.views = deque(maxlen=30)
        self.rejected = {}

    def check(self, row, anchors, public):
        now = row["t_ms"]
        while self.views and now - self.views[0].ms > 3500:
            self.views.popleft()
        end = view(row)
        announced = {e["id"] for e in row["changes"] if e["kind"] == "discard"}
        present = {t["id"] for t in row["tiles"]}
        self.rejected = {
            i: v
            for i, v in self.rejected.items()
            if i in present
            and now - v["ms"] < 2400
            and i not in announced
            and v["origin"]["id"] in anchors
            and (
                i not in end.cells
                or end.cells[i][:2] == (v["code"], v["origin"]["seat"])
            )
        }
        for i, (code, seat, _, _) in end.cells.items():
            if i in announced or i in anchors or i in self.rejected:
                continue
            for j, a in anchors.items():
                if (
                    j in present
                    or a["seat"] != seat
                    or a["code"] == code
                    or now - a["ms"] > 2400
                    or not any(v["id"] == j for v in public.get(key(a), []))
                ):
                    continue
                refs = []
                for prior in reversed(self.views):
                    if (
                        i in prior.visible
                        or j not in prior.cells
                        or prior.cells[j][:2] != (a["code"], seat)
                    ):
                        continue
                    near = project(prior, j, end, i)
                    if near and (not refs or refs[-1]["ms"] - prior.ms >= 100):
                        refs.append(dict(near, frame=prior.frame, ms=prior.ms))
                        if len(refs) == 2:
                            self.rejected[i] = {
                                "origin": a,
                                "ms": now,
                                "code": code,
                                "references": refs,
                            }
                            break
                if i in self.rejected:
                    break
        self.views.append(end)
        return self.rejected
