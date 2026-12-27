"""Independent provenance checks for retained river records. For offline replay only."""

import itertools

from action_memory import key, readable


class RiverProof:
    def __init__(self):
        self.plays = {}
        self.sources = {}
        self.previous = {}
        self.active = {}
        self.moves = set()

    def _verify(self, row, v, proof):
        start = proof["play_frame"]
        stop = proof["next_frame"]
        who = v["id"]
        name = key(v)
        frames = proof["reads"]
        first = self.plays.get(start)
        later = self.plays.get(stop)
        if (
            v["zone"] != "river"
            or not first
            or not later
            or not start < stop < row["frame"]
            or first[:3] != (who, v["seat"], v["code"])
            or later[0] == who
            or later[1] == v["seat"]
            or not 900 <= later[3] - first[3] <= 12000
            or any(start < f < stop for f in self.plays)
            or len(frames) < 3
            or frames != sorted(set(frames))
            or frames[0] != start
            or frames[-1] >= stop
        ):
            raise ValueError("牌河保留缺少实际报出或后续独立弃牌")
        times = []
        for f in frames:
            hit = self.sources.get((f, who))
            if not hit or hit[0] != name or not hit[2]:
                raise ValueError("缺少连续清晰的公开牌河读数")
            times.append(hit[1])
        if not 400 <= times[-1] - times[0] <= 2400 or any(
            b - a < 150 for a, b in itertools.pairwise(times)
        ):
            raise ValueError("牌河读数时间不符")
        actual = self.sources.get((v["frame"], who))
        if (
            not actual
            or actual[:2] != (name, v["ms"])
            or v["frame"] < frames[-1]
            or row["t_ms"] - v["ms"] <= 30000
            or (who, start) in self.moves
        ):
            raise ValueError("已过期的牌缺少来源，或已发生转移")

    def step(self, row, entry):
        if row["reset"]:
            self.__init__()
        f = row["frame"]
        for t in row["tiles"]:
            if t["zone"] != "river" or not readable(t):
                continue
            scores = t.get("river_scores")
            supported = bool(
                scores
                and scores[t["seat"]] >= 0.9
                and t["state"] == "clear"
                and not (
                    t.get("border") or t.get("inferred_link") or t.get("seat_pending")
                )
                and t["zone_score"] >= 0.9
                and t["seat_score"] >= 0.92
                and (t["confidence"] or 0) >= 0.94
            )
            self.sources[f, t["id"]] = key(t), row["t_ms"], supported
        for e in row["changes"]:
            if e["kind"] == "discard":
                self.plays[f] = e["id"], e["seat"], e["code"], row["t_ms"]
        announced = {}
        for note in entry["updates"]:
            if note["kind"] == "river_retained":
                src = note["source"]
                announced[src["id"]] = (
                    src,
                    {k: note[k] for k in ("play_frame", "reads", "next_frame")},
                )
            if note["kind"] in (
                "river_to_meld",
                "river_taken",
                "source_vacated",
                "group_arrival",
            ):
                i = (
                    note["removed"]["id"]
                    if note["kind"] != "river_to_meld"
                    else note["id"]
                )
                self.moves.update(
                    (i, n) for n, event in self.plays.items() if event[0] == i
                )
        current = {}
        for item in entry["items"]:
            if "retained_river" not in item:
                continue
            src = item.copy()
            proof = src.pop("retained_river")
            i = src["id"]
            if (
                i in current
                or sum(t["id"] == i or key(t) == key(src) for t in entry["items"]) != 1
            ):
                raise ValueError("牌河延期与其他库存重复")
            self._verify(row, src, proof)
            prev = self.previous.get(i)
            if i not in self.active:
                if announced.pop(i, None) != (src, proof) or prev != src:
                    raise ValueError("牌河延期没有连续的原记录或更新依据")
            elif self.active[i] != item or prev != item:
                raise ValueError("牌河延期期间来源被替换")
            if any(
                (
                    v["id"] == i
                    and (
                        v.get("event_uncertain")
                        or v.get("old_id") is not None
                        or readable(v)
                        and key(v) != key(src)
                    )
                )
                or v.get("old_id") == i
                or (v["id"] != i and readable(v) and key(v) == key(src))
                for v in row["tiles"]
            ):
                raise ValueError("牌河延期与当前观测冲突")
            current[i] = item
        if announced:
            raise ValueError("登记延期却没有保留对应副本")
        self.previous = {v["id"]: v for v in entry["items"] if v["zone"] == "river"}
        self.active = current
        return current
