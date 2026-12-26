"""Causal, short-lived river observations with camera-compensated vacancy tests."""

from collections import deque
from dataclasses import dataclass

import numpy as np
from landings import Landings, centre
from river_links import Links


class Trail:
    def __init__(self):
        self.past = deque(maxlen=90)

    def step(self, row, motion):
        now = row["t_ms"]
        if motion is None:
            self.past.clear()
        while self.past and now - self.past[0][0] > 2200:
            self.past.popleft()
        if motion is not None:
            H = np.float64(motion)
            for _, matrix, _, _, _ in self.past:
                matrix[:] = H @ matrix

    def save(self, row):
        w, h = row["size"]
        xy = np.float32([t["quad"] for t in row["tiles"]]).reshape(-1, 4, 2).mean(1) * (
            640 / w
        )
        self.past.append(
            (
                row["t_ms"],
                np.eye(3),
                xy,
                tuple(t.copy() for t in row["tiles"]),
                640 * h / w,
            )
        )

    def nearby(self, t, width):
        x, r = centre(t, width)
        if r < 1:
            return
        for ms, H, points, tiles, height in reversed(self.past):
            try:
                v = np.linalg.solve(H, [*x, 1.0])
            except np.linalg.LinAlgError:
                break
            if abs(v[2]) < 1e-6 or not len(points):
                break
            point = v[:2] / v[2]
            if min(*point, 640 - point[0], height - point[1]) < 0.75 * r:
                break
            ds = np.linalg.norm(points - point, axis=1) / r
            i = ds.argmin()
            yield ms, tiles[i], ds[i]

    def vacancy(self, t, width):
        empty = []
        for ms, old, dist in self.nearby(t, width):
            if dist >= 0.65:
                empty.append(ms)
                if len(empty) >= 3 and empty[0] - ms >= 180:
                    return True
            elif (
                old["id"] == t["id"]
                or old["zone"] == "moving"
                or old["state"] in ("carried", "occluded", "uncertain")
                and not old["code"]
            ):
                empty.clear()
            else:
                return False
        return False


@dataclass
class Read:
    ms: float
    code: str
    votes: tuple
    frame: int


class RiverGate(Landings):
    """Two readable frames may be all the evidence before the tile is claimed."""

    def __init__(self):
        super().__init__()
        self.trail = Trail()
        self.links = Links()
        self.reads = {}
        self.first = {}
        self.published = {}
        self.burst_until = -1
        self.recent_play = -1e6

    def _batch(self, row):
        now = row["t_ms"]
        ids = {
            e["id"]
            for e in row["changes"]
            if e["kind"] == "transfer"
            and e["previous"] == "hand"
            and e["zone"] in ("river", "meld")
        }
        if len(ids) >= 4:
            self.burst_until = now + 850
        if now <= self.burst_until:
            for i in ids:
                self.blocked[i] = "reveal"
            return len(ids)
        return 0

    def _observe(self, row, scores):
        now = row["t_ms"]
        self.reads = {k: q for k, q in self.reads.items() if now - q[-1].ms <= 450}
        ready = {}
        own = {
            e["id"]
            for e in row["changes"]
            if e.get("previous") == "hand"
            and e.get("zone") == "river"
            and e["seat"] == 0
        }
        delayed = set()
        for t in row["tiles"]:
            i = t["id"]
            if (
                t["zone"] != "river"
                or not t["code"]
                or t["surface"] != "face"
                or t.get("event_uncertain")
                or t.get("region_conflict")
                or self.blocked.get(i) not in (None, "reveal")
            ):
                continue
            self.first.setdefault(i, now)
            if now - self.first[i] > 1400 or i in self.emitted:
                continue
            p = scores.get(i)
            if p is None or sum(p) < 0.75:
                continue
            q = self.reads.setdefault(i, deque(maxlen=5))
            if q and t["code"] != q[-1].code:
                q.clear()
            q.append(Read(now, t["code"], p, row["frame"]))
            if len(q) < 2 or now - q[0].ms < 100:
                continue
            recent = list(q)[-2:]
            votes = np.array([a.votes for a in recent])
            side = int(votes.mean(0).argmax())
            conf = float(votes[:, side].mean())
            # Ignore an early, occluded view when two clear readings agree
            # on another seat. Do not average a strong contradiction into a play.
            window = np.array([a.votes for a in list(q)[-3:]])
            strong = window[-1].argmax()
            if window[-1, strong] >= 0.90 and (window[:, strong] >= 0.90).sum() >= 2:
                side = int(strong)
                conf = float(window[window[:, side] >= 0.90, side].mean())
                votes = window[window[:, side] >= 0.90]
            if (
                votes[:, side].min() >= 0.86
                or (len(q) >= 3 and conf >= 0.75 and votes[:, side].min() >= 0.55)
            ) and t["seat"] != side:
                t.update(seat=side, seat_score=round(conf, 4), seat_rechecked=True)
                for c in row["changes"]:
                    if c["id"] == i:
                        c["seat"] = side
            if t["seat"] is not None and p[t["seat"]] < 0.1 and max(p) > 0.9:
                delayed.add(i)
            if t["seat"] != side or t.get("border") or t["state"] != "clear":
                continue
            if conf < 0.67 or votes[:, side].min() < 0.53:
                continue
            if not self.trail.vacancy(t, row["size"][0]) and not (
                i in own and conf >= 0.9
            ):
                continue
            if (
                self.blocked.get(i) == "reveal"
                and now > self.burst_until
                and t.get("seat_rechecked")
                and t["seat"] not in self.opened
                and conf >= 0.95
                and sum(
                    u["seat"] == side and u["surface"] == "back" and u["zone"] == "hand"
                    for u in row["tiles"]
                )
                >= 3
            ):
                del self.blocked[i]
            ready[i] = (t, conf, recent[0].frame)
        row["changes"] = [
            e
            for e in row["changes"]
            if e["kind"] != "discard" or e["id"] not in delayed
        ]
        for i in delayed:
            self.pending.pop(i, None)
        return ready

    def _cluster(self, row, ready):
        now = row["t_ms"]
        proposed = {e["id"] for e in row["changes"] if e["kind"] == "discard"}
        novel = [
            t
            for t in row["tiles"]
            if t["zone"] == "river"
            and t["code"]
            and t["seat"] is not None
            and now - self.first.get(t["id"], -1e6) <= 600
            and t["id"] not in self.emitted
        ]
        blocked = set()
        for t in novel:
            if t["id"] not in ready and t["id"] not in proposed:
                continue
            x, r = centre(t, row["size"][0])
            for other in novel:
                if t is other or t["seat"] != other["seat"]:
                    continue
                y, s = centre(other, row["size"][0])
                if np.linalg.norm(x - y) <= 2.5 * max(s, r) and self.trail.vacancy(
                    other, row["size"][0]
                ):
                    blocked.update((t["id"], other["id"]))
        for i in blocked:
            self.blocked[i] = "multiple"
        return blocked

    def step(self, raw, row):
        q = {
            tuple(map(tuple, o["quad"])): o["prob"][4:8]
            for o in raw["tiles"]
            if o["surface"] == "face"
        }
        scores = {
            t["id"]: q.get(tuple(map(tuple, t["quad"])))
            for t in row["tiles"]
            if t["zone"] == "river"
        }
        hints = {
            tuple(map(tuple, o["quad"])): o["hint"] for o in raw["tiles"] if "hint" in o
        }
        self.process(
            row,
            raw["motion"],
            scores,
            {
                t["id"]: hints.get(tuple(map(tuple, t["quad"])))
                for t in row["tiles"]
                if t["zone"] == "meld"
            },
        )

    def process(self, row, motion, scores, hints):
        scores = {self.links.labels.get(i, i): p for i, p in scores.items()}
        hints = {self.links.labels.get(i, i): p for i, p in hints.items()}
        self.links.restore(row)
        now = row["t_ms"]
        self.trail.step(row, motion)
        n = self._batch(row)
        ready = self._observe(row, scores)
        blocked = self._cluster(row, ready)
        known = set(self.last_public)
        super().step({"size": row["size"], "t_ms": now, "motion": motion}, row)
        if n >= 4:
            row["reviews"].append({"reason": "batch", "seat": None, "count": n})
        if blocked and not any(u["reason"] == "multiple" for u in row["reviews"]):
            row["reviews"].append(
                {"reason": "cluster", "seat": None, "count": len(blocked)}
            )
        if any(c["kind"] == "discard" for c in row["changes"]):
            self.recent_play = now
        if len(ready) == 1 and now - self.recent_play > 1000 and now > self.burst_until:
            i, (t, _, before) = next(iter(ready.items()))
            key = t["seat"], t["code"]
            if (
                self.published.get((i, t["code"])) == before
                and t["zone"] == "river"
                and i not in self.blocked
                and i not in self.emitted
                and key not in self.last_report
                and t["seat"] not in self.opened
                and (i in self.pending or key not in known or t.get("seat_rechecked"))
            ):
                p = self.pending.get(i)
                if (
                    p
                    or t["seat"] == 0
                    or any(
                        u["zone"] == "hand"
                        and u["seat"] == t["seat"]
                        and u["surface"] == "back"
                        for u in row["tiles"]
                    )
                ):
                    self.pending.pop(i, None)
                    when = p["t_ms"] if p and (p["seat"], p["code"]) == key else now
                    row["changes"].append(
                        {
                            "kind": "discard",
                            "id": i,
                            "seat": t["seat"],
                            "code": t["code"],
                            "t_ms": when,
                            "reported_ms": now,
                            "basis": "short_landing" if p else "observed_vacancy",
                            "support_frame": before,
                        }
                    )
                    t.pop("pending_landing", None)
                    self.emitted.add(i)
                    self.last_report[key] = self.recent_play = now
        self.links.step(row, self.trail, hints)
        self.published.update(
            {
                (t["id"], t["code"]): row["frame"]
                for t in row["tiles"]
                if t["zone"] == "river" and t["code"] and not t.get("event_uncertain")
            }
        )
        self.trail.save(row)
