"""Conservative cross-area links and public event checks, using only observations so far."""

from collections import Counter

import numpy as np
from tracking import Tracker, snapshot


class Flow(Tracker):
    def reset(self):
        super().reset()
        self.reports = {}
        self.hints = {}
        self.established = set()
        self.ambiguous = set()

    def step(self, row):
        # Hints are internal classifier evidence. Never pass them through in JSON.
        hints = {
            tuple(map(tuple, t["quad"])): t["hint"] for t in row["tiles"] if "hint" in t
        }
        if hints:
            row = dict(
                row,
                tiles=[
                    {k: v for k, v in t.items() if k != "hint"} for t in row["tiles"]
                ],
            )
        result = super().step(row)
        if result.get("duplicate"):
            return result
        now = result["t_ms"]
        self._reconnect(result, now)
        self._resolve(result, now, hints)
        result["groups"] = snapshot(result["tiles"])
        return result

    def _reconnect(self, result, now):
        # Suppressed overlaps still have a current observation and are not free IDs.
        visible = {t.id for t in self.tracks if t.t == now}
        active = {t.id: t for t in self.tracks}
        changes = result["changes"]
        for t in result["tiles"]:
            if t["zone"] != "river" or t["seat"] is None or t["id"] not in active:
                continue
            cur = active[t["id"]]
            if (
                cur.hits > 2
                or cur.last_zone not in (None, "river")
                or cur.origin
                or t.get("region_conflict")
            ):
                continue
            # A confirmed, motion-compensated public resting place may be
            # re-detected after a hand blocks it. Never merge two visible copies.
            matches = [
                s
                for s in self.tracks
                if s.id not in visible
                and s.last_zone == "river"
                and s.last_seat == t["seat"]
                and s.name
                and s.name == t["code"]
                and np.linalg.norm(cur.centre - s.centre)
                < 0.55 * max(cur.scale, s.scale)
                and now - s.t < 2000
            ]
            if not matches and t["seat"] != 0 and cur.candidate and cur.hits == 1:
                if not any(
                    x["zone"] == "hand" and x["seat"] == t["seat"]
                    for x in result["tiles"]
                ):
                    continue
                # A grasp can cover several backs. Count all recent disappearances,
                # including very brief ones, when checking for multiple sources.
                matches = [
                    s
                    for s in self.tracks
                    if s.id not in visible
                    and s.last_zone == "hand"
                    and s.last_seat == t["seat"]
                    and s.surface == "back"
                    and s.hits >= 2
                    and now - s.t <= 1750
                    and not s.played
                ]
                if len(matches) != 1 or now - matches[0].t < 450:
                    continue
                if (
                    sum(
                        x["zone"] == "river"
                        and x["seat"] == t["seat"]
                        and x["seen"] == 1
                        for x in result["tiles"]
                    )
                    != 1
                ):
                    continue
            if len(matches) != 1:
                continue
            source = matches[0]
            previous = cur.id
            for e in changes:
                if e["id"] == previous:
                    e["id"] = source.id
            visible.remove(previous)
            visible.add(source.id)
            cur.id = source.id
            cur.hits += source.hits
            cur.last_zone = source.last_zone
            cur.last_seat = source.last_seat
            cur.played = source.played
            cur.last_play = source.last_play
            if source.last_zone == "river":
                cur.candidate = False
                changes[:] = [e for e in changes if e["id"] != cur.id]
            t.update(id=cur.id, seen=cur.hits, status="recovered", inferred_link=True)
            t["link_reason"] = source.last_zone
            self.tracks = [tr for tr in self.tracks if tr is not source]

    def _resolve(self, result, now, hints):
        changes = result["changes"]
        active = {t.id for t in self.tracks}
        self.ambiguous.intersection_update(active)
        self.reports = {k: ms for k, ms in self.reports.items() if now - ms < 1800}
        # Two independent simultaneous additions cannot define one ordered throw.
        # Keep the observations and require review rather than inferring their order.
        plays = [c for c in changes if c["kind"] == "discard"]
        if len(plays) > 1:
            self.ambiguous.update(c["id"] for c in plays)
        for c in plays:
            key = (c["seat"], c["code"])
            if key in self.reports or c["id"] in self.ambiguous:
                changes.remove(c)
                self.ambiguous.add(c["id"])
            else:
                self.reports[key] = now
        votes = {}
        hand_faces = Counter(
            t["seat"]
            for t in result["tiles"]
            if t["zone"] == "hand" and t["surface"] == "face" and t["seat"] is not None
        )
        self.established.intersection_update(active)
        for t in result["tiles"]:
            key = t["id"]
            if key in self.ambiguous:
                t["event_uncertain"] = True
                if t["zone"] == "river":
                    t.update(
                        zone="unknown", seat=None, zone_score=None, seat_score=None
                    )
            if t["zone"] != "meld" or t["seat"] is None or t.get("region_conflict"):
                continue
            # An opened hand can look like an exposed set beside it. Do not
            # publicize its name while area evidence is still ambiguous.
            if (
                hand_faces[t["seat"]] >= 4
                and key not in self.established
                and t["zone_score"] < 0.9
            ):
                if t["seat"] != 0:
                    t.update(code=None, state="uncertain")
                t.update(zone="unknown", seat=None, zone_score=None, seat_score=None)
                continue
            if hand_faces[t["seat"]] < 4 and t["zone_score"] >= 0.9 and t["seen"] >= 2:
                self.established.add(key)
            # A far-end exposed set is often too small to name in a single frame.
            # Only use a repeated, high confidence prediction on the same track.
            hint = hints.get(tuple(map(tuple, t["quad"])))
            if (
                hint
                and key in self.established
                and hand_faces[t["seat"]] < 4
                and t["zone_score"] >= 0.9
                and t["state"] == "small"
                and t["surface"] == "face"
                and hint[1] >= 0.98
            ):
                prior = self.hints.get(key)
                votes[key] = (t["seat"], hint[0])
                if prior == votes[key]:
                    t.update(code=hint[0], confidence=hint[1], multi_frame=True)
            elif t["code"]:
                votes[key] = (t["seat"], t["code"])
        self.hints = votes
        unknown = {t["id"] for t in result["tiles"] if t["zone"] == "unknown"}
        changes[:] = [c for c in changes if c["id"] not in unknown]
