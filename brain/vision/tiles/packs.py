"""Persistent exposed sets. A pattern can reject a reading, never supply a missing face."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from action_memory import evidence, readable
from continuity import Continuity
from melds import public_face


def pattern(codes):
    if len(codes) == 4 and len(set(codes)) == 1:
        return "kong"
    if len(codes) != 3:
        return None
    if len(set(codes)) == 1:
        return "pung"
    a, b, c = sorted(codes)
    if a[0] == b[0] == c[0] and int(a[1]) + 1 == int(b[1]) == int(c[1]) - 1:
        return "chow"
    return None


def alignment(tiles):
    """Measure spacing and direction in projected tile widths rather than pixels."""
    q = np.float32([t["quad"] for t in tiles])
    p = q.mean(1)
    delta = p[:, None, :] - p[None, :, :]
    dist = (delta**2).sum(2)
    i, j = np.unravel_index(dist.argmax(), dist.shape)
    length = float(np.sqrt(dist[i, j]))
    if length <= 1:
        return None
    direction = delta[i, j] / length
    along = p @ direction
    order = along.argsort()
    gap = np.diff(along[order])
    pitch = length / (len(q) - 1)
    off = np.ptp(p @ np.array([-direction[1], direction[0]]))
    if gap.min() < 0.51 * pitch or gap.max() > 1.53 * pitch or off > 0.40 * pitch:
        return None
    edges = (q[:, [1, 2]] + q[:, [2, 3]] - q[:, [0, 1]] - q[:, [3, 0]]) * 0.5
    sizes = np.linalg.norm(edges, axis=2)
    if sizes.min() < 1:
        return None
    similarity = abs(edges @ direction) / sizes
    best = similarity.argmax(1)
    ratios = pitch / sizes[np.arange(len(q)), best]
    if similarity.max(1).min() < 0.72 or np.any((ratios < 0.50) | (ratios > 1.90)):
        return None
    return float(off / pitch + np.mean(abs(ratios - 1)) + np.std(gap) / pitch)


@dataclass
class Pack:
    number: int
    seat: int
    codes: tuple
    witnesses: list
    first: int
    frame: int
    ms: float

    @property
    def ids(self):
        return {v["id"] for v in self.witnesses}

    def dump(self):
        return {
            "pack": self.number,
            "seat": self.seat,
            "kind": pattern(self.codes),
            "codes": list(self.codes),
            "ids": [v["id"] for v in self.witnesses],
            "first_frame": self.first,
            "frame": self.frame,
            "ms": self.ms,
        }


class PackInventory(Continuity):
    def __init__(self):
        super().__init__()
        self.packs = []
        self.trials = {}
        self.readings = {}
        self.serial = 0
        self.new_call = {}
        self.held_faces = {}
        self.full_start = False
        self.adjacent = {}
        self.disputes = {}

    def _groups(self, row):
        now = row["t_ms"]
        self.readings = {
            k: v for k, v in self.readings.items() if now - v["ms"] <= 1100
        }
        exposed = Counter(
            t["seat"]
            for t in row["tiles"]
            if t["surface"] == "face" and t["zone"] == "hand" and t["seat"] != 0
        )
        by_seat = defaultdict(list)
        direct = {
            t["id"]: t
            for k, items in self.public.items()
            if k[0] == "meld"
            for t in items
            if now - t["ms"] <= 2500
        }
        for t in row["tiles"]:
            seat, i = t["seat"], t["id"]
            if t.get("old_id") is not None:
                self.readings.pop(t["old_id"], None)
                self.readings.pop(i, None)
            if (
                not public_face(t)
                or exposed[seat] >= 3
                or t["seat_score"] < 0.78
                or t["zone_score"] < 0.7
            ):
                self.readings.pop(i, None)
                continue
            if readable(t):
                self.readings[i] = evidence(t, row)
            if i not in self.readings and i in direct and direct[i]["seat"] == seat:
                self.readings[i] = direct[i]
            if i in self.readings and self.readings[i]["seat"] == seat:
                by_seat[seat].append(t)
        for seat, tiles in by_seat.items():
            if not 3 <= len(tiles) <= 16:
                continue
            choices = []
            for n in (4, 3):
                for seq in combinations(tiles, n):
                    refs = sorted(
                        (self.readings[t["id"]] for t in seq),
                        key=lambda item: (item["code"], item["id"]),
                    )
                    if sum(v["frame"] == row["frame"] for v in refs) < 2:
                        continue
                    codes = tuple(sorted(v["code"] for v in refs))
                    kind = pattern(codes)
                    if not kind:
                        continue
                    if seat == 0 and kind != "kong" and self.full_start:
                        prior = any(
                            p.seat == seat
                            and (
                                p.codes == codes
                                or len(p.ids & {t["id"] for t in seq}) >= 2
                            )
                            for p in self.packs
                        )
                        call = self.new_call.get(seat)
                        if not prior and (
                            not call
                            or now - call["ms"] > 8000
                            or call["code"] not in codes
                        ):
                            continue
                    error = alignment(seq)
                    if error is None:
                        # An added fourth tile can sit apart from the old triple.
                        if kind != "kong" or not any(
                            p.seat == seat and p.codes == codes[:3] for p in self.packs
                        ):
                            continue
                        if not any(
                            alignment(three) is not None
                            for three in combinations(seq, 3)
                        ):
                            continue
                        error = 2
                    choices.append((-n, error, codes, refs))
            occupied = set()
            for _, _, codes, refs in sorted(choices, key=lambda item: item[:3]):
                ids = frozenset(r["id"] for r in refs)
                if occupied & ids:
                    continue
                occupied.update(ids)
                yield seat, codes, refs, ids

    def _commit(self, row, seat, codes, refs, first, previous=None):
        if previous:
            number = previous.number
            self.packs.remove(previous)
            self.disputes.pop(number, None)
            reason = (
                "pack_upgraded"
                if len(codes) > len(previous.codes)
                else "pack_corrected"
            )
        else:
            self.serial += 1
            number = self.serial
            reason = "pack_confirmed"
        pack = Pack(number, seat, codes, refs, first, row["frame"], row["t_ms"])
        self.packs.append(pack)
        self.notes.append(
            dict(
                pack.dump(),
                kind=reason,
                previous=list(previous.codes) if previous else [],
            )
        )
        self.new_call.pop(seat, None)
        self.adjacent = {k: v for k, v in self.adjacent.items() if v["seat"] != seat}

    def _remember(self, row):
        now = row["t_ms"]
        self.trials = {k: v for k, v in self.trials.items() if now - v[1] <= 1000}
        for u in self.notes:
            if u["kind"] == "river_to_meld":
                self.new_call[u["seat"]] = u
        used = set()
        groups = list(self._groups(row))
        groups.sort(
            key=lambda g: (
                not any(p.seat == g[0] and p.codes == g[1] for p in self.packs)
            )
        )
        for seat, codes, refs, ids in groups:
            others = [p for p in self.packs if p.seat == seat]
            same = [p for p in others if p.codes == codes and p.number not in used]
            upgrade = next(
                (p for p in others if len(codes) == 4 and p.codes == codes[:3]), None
            )
            if len(codes) == 3 and any(
                len(p.codes) == 4 and p.codes[:3] == codes for p in others
            ):
                continue
            if same:
                pack = max(same, key=lambda p: len(p.ids & ids))
                used.add(pack.number)
                # Refresh with original observation timestamps only.
                self.disputes.pop(pack.number, None)
                self.trials = {
                    k: v
                    for k, v in self.trials.items()
                    if k[0] != seat or len(v[2] & ids) < 2
                }
                if not any(p.ids & ids for p in self.packs if p != pack):
                    pack.frame, pack.ms = row["frame"], now
                    pack.witnesses = refs
                continue
            conflict = next((p for p in others if len(p.ids & ids) >= 2), None)
            target = upgrade or conflict
            if any(p != target and p.ids & ids for p in self.packs):
                continue
            if (
                conflict
                and not upgrade
                and conflict.number not in used
                and self.disputes.get(conflict.number) != codes
            ):
                self.disputes[conflict.number] = codes
                self.notes.append(
                    {
                        "kind": "pack_disputed",
                        "seat": seat,
                        "pack": conflict.number,
                        "frame": row["frame"],
                        "ms": now,
                        "previous": list(conflict.codes),
                        "codes": list(codes),
                    }
                )
            if not target and len(others) >= 4:
                continue
            if (
                others
                and not target
                and not any(p.number in used for p in others)
                and seat not in self.new_call
            ):
                continue
            slot = sum(p.codes == codes for p in others)
            k = seat, codes, slot
            trial = self.trials.get(k)
            if trial is None or len(trial[2] & ids) < 2:
                self.trials[k] = (row["frame"], now, ids, now, 1)
                continue
            first, _, _, start, n = trial
            self.trials[k] = (first, now, ids, start, n + 1)
            if now - start < 90:
                continue
            if conflict and not upgrade:
                if (
                    conflict.number in used
                    or n + 1 < 4
                    or now - start < 500
                    or now - conflict.ms < 500
                ):
                    continue
                if len(codes) < len(conflict.codes):
                    continue
            self._commit(row, seat, codes, refs, first, target)
            used.add(self.packs[-1].number)
            del self.trials[k]

    def _public(self, entries, confirmed, row):
        if len(self.hand) >= 13 and not self.claimed.get(0):
            self.full_start = True
        original = super()._public(entries, confirmed, row)
        # Suppress an apparent chow in the wearer's original row of 13.
        # A separately confirmed four-of-a-kind can still enter below.
        if self.full_start and not self.claimed.get(0):
            original = [t for t in original if (t["zone"], t["seat"]) != ("meld", 0)]
        self._remember(row)
        if not self.packs:
            return original
        seen = {i for pack in self.packs for i in pack.ids}
        known = Counter()
        stable = []
        for p in self.packs:
            known[p.seat] += len(p.witnesses)
            stable.extend(dict(v, pack=p.number) for v in p.witnesses)
        # Preserve partial independent readings only when they were
        # visible alongside every tile in the confirmed sets on that side.
        visible = {t["id"] for t in row["tiles"] if public_face(t)}
        self.adjacent = {
            k: v for k, v in self.adjacent.items() if row["t_ms"] - v["ms"] <= 30000
        }
        for item in original:
            if item["id"] in seen:
                continue
            seat = item["seat"]
            if item["zone"] == "meld" and known[seat]:
                action = self.new_call.get(seat)
                if (
                    not action
                    or item["ms"] < action["ms"]
                    or row["t_ms"] - action["ms"] > 30000
                ):
                    if (
                        seat
                        and item["ms"] == row["t_ms"]
                        and item["id"] in visible
                        and all(
                            p.ids <= visible and p.frame == row["frame"]
                            for p in self.packs
                            if p.seat == seat
                        )
                    ):
                        self.adjacent[item["id"]] = item
                    if self.adjacent.get(item["id"]) != item:
                        continue
            stable.append(item)
        return stable

    def _own(self, entries, confirmed, public, row):
        old = Counter(t["code"] for t in self.hand)
        held = super()._own(entries, confirmed, public, row)
        now = row["t_ms"]
        self.held_faces = {
            i: v for i, v in self.held_faces.items() if now - v["ms"] <= 2400
        }
        before = self.held_faces.copy()
        visible = [t for t in row["tiles"] if t["zone"] == "hand" and t["seat"] == 0]
        for t in row["tiles"]:
            if t["zone"] not in ("hand", "moving", "unknown") or t.get(
                "region_conflict"
            ):
                self.held_faces.pop(t["id"], None)
        for t in visible:
            if (
                readable(t)
                and not t.get("border")
                and t["state"] == "clear"
                and (t.get("confidence") or 0) >= 0.97
                and t["zone_score"] >= 0.85
                and t["seat_score"] >= 0.9
            ):
                self.held_faces[t["id"]] = evidence(t, row)
        base = 13 - 3 * self.meld_count
        if (
            self.hand_time is None
            or self.opening.waiting is not None
            or len(visible) not in (base, base + 1)
            or len(visible) < 4
            or not old
            or any(e["kind"] == "hand_replaced" for e in self.notes)
        ):
            return held
        named = {v["id"]: v for v in entries if v["zone"] == "hand"}
        old_ids = {v["id"] for v in public}
        missing = []
        stable = 0
        for t in visible:
            i = t["id"]
            if (
                i in old_ids
                or t.get("inferred_link")
                or t.get("region_conflict")
                or t.get("event_uncertain")
            ):
                return held
            prior = before.get(i)
            if t.get("old_id") is not None:
                return held
            if i in named:
                if prior and prior["code"] == t["code"]:
                    stable += 1
                elif self.held_faces.get(i, {}).get("ms") != now:
                    return held
            elif (
                prior
                and t["surface"] == "face"
                and t["state"] in ("uncertain", "occluded")
                and t["zone_score"] >= 0.85
                and t["seat_score"] >= 0.90
                and not t.get("border")
            ):
                missing.append(prior)
            else:
                return held
        if len(missing) > 1 or stable < len(visible) - 2:
            return held
        full = list(named.values()) + missing
        codes = Counter(v["code"] for v in full)
        if (codes - old).total() > 1 or (old - codes).total() > 1:
            return held
        if max((codes + Counter(t["code"] for t in public)).values(), default=0) > 4:
            return held
        plays = [e for e in row["changes"] if e["kind"] == "discard" and e["seat"] == 0]
        if plays and (len(full) != base or any(e["id"] in named for e in plays)):
            return held
        if Counter(v["code"] for v in held) != codes:
            self.notes.append(
                {
                    "kind": "hand_confirmed",
                    "frame": row["frame"],
                    "ms": now,
                    "count": len(full),
                    "retained": [{"id": v["id"], "frame": v["frame"]} for v in missing],
                }
            )
            self.hand = full
            self.hand_time = min(t["ms"] for t in full)
            return full
        return held

    def step(self, row):
        state = super().step(row)
        state["packs"] = [
            dict(p.dump(), disputed=p.number in self.disputes) for p in self.packs
        ]
        return state
