"""Observation-only replay. No studio data, judge, rule, or game clock."""

import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from blind import profiles_from
from features import CODES
from tracking import HOLD, snapshot


def usable(t):
    return (
        t["zone"] in ("hand", "river", "meld")
        and t["seat"] is not None
        and (t["zone"] != "hand" or t["seat"] == 0)
        and not t.get("region_conflict")
        and t["surface"] == "face"
        and bool(t["code"])
    )


def validate_row(row, index, previous_ms, segment):
    ms = row["t_ms"]
    if (
        row["frame"] != index
        or not math.isfinite(ms)
        or ms <= previous_ms
        or not isinstance(row["reset"], bool)
        or row["segment"] != segment + int(row["reset"])
    ):
        raise ValueError(f"帧次、时间或连续段异常 #{index}")
    ids = set()
    for t in row["tiles"]:
        q = np.float32(t["quad"])
        if (
            q.shape != (4, 2)
            or not np.isfinite(q).all()
            or not cv2.isContourConvex(q)
            or t["id"] in ids
            or type(t["id"]) != int
            or t["id"] <= 0
            or t["surface"] not in ("face", "back")
            or t["zone"] not in ("hand", "river", "meld", "wall", "unknown", "moving")
            or t["seat"] not in (0, 1, 2, 3, None)
            or (t["code"] is not None and t["code"] not in CODES)
        ):
            raise ValueError(f"跟踪编号、区域、牌种或四角异常 #{index}")
        ids.add(t["id"])
    if row["groups"] != snapshot(row["tiles"]):
        raise ValueError(f"分组统计与逐张观测不符 #{index}")
    for c in row["changes"]:
        if (
            c["id"] not in ids
            or not 0 <= c["t_ms"] <= ms
            or c["kind"] not in ("discard", "transfer")
            or c["seat"] not in (0, 1, 2, 3, None)
            or (c["code"] is not None and c["code"] not in CODES)
        ):
            raise ValueError(f"事件、目标或报告时间异常 #{index}")


class Ledger:
    """Stable observations only. A track can contribute to at most one location."""

    def __init__(self):
        self.stable = {}
        self.last = {}

    def step(self, row):
        now = row["t_ms"]
        if row["reset"]:
            self.stable.clear()
            self.last.clear()
        self.stable = {
            i: entry for i, entry in self.stable.items() if now - entry["ms"] <= HOLD
        }
        current = {}
        for t in row["tiles"]:
            i = t["id"]
            if not usable(t):
                if (
                    t["zone"] == "moving"
                    or t["surface"] == "back"
                    or (t["zone"] == "hand" and t["seat"] != 0)
                ):
                    self.stable.pop(i, None)
                continue
            key = (t["zone"], t["seat"], t["code"])
            current[i] = key
            if self.last.get(i) != key:
                self.stable.pop(i, None)
                continue
            self.stable[i] = {
                "id": i,
                "zone": t["zone"],
                "seat": t["seat"],
                "code": t["code"],
                "ms": now,
            }
        self.last = current
        return list(self.stable.values())


def replay(tracks: Path, dest: Path, profile="v06"):
    if profile in ("v18", "v182"):
        from turn_memory import TurnMemory
        from verification import VerifiedInventory

        state = VerifiedInventory()
        turns = TurnMemory()
        if profile == "v182":
            from v182 import RiverEvidence

            review = RiverEvidence()
    elif profile == "v17":
        from verification import VerifiedInventory

        state = VerifiedInventory()
    elif profile == "v16":
        from recovery import RecoveryInventory

        state = RecoveryInventory()
    elif profile == "v15c":
        from position_check import PositionInventory

        state = PositionInventory()
    elif profile == "v15b":
        from transfer_window import TransferInventory

        state = TransferInventory()
    elif profile == "v15":
        from reconcile import ReconciledInventory

        state = ReconciledInventory()
    elif profile == "v14":
        from river_stay import RiverInventory

        state = RiverInventory()
    elif profile == "v13":
        from moves import MoveInventory

        state = MoveInventory()
    elif profile == "v12":
        from packs import PackInventory

        state = PackInventory()
    elif profile in ("v10", "v11"):
        from continuity import Continuity

        state = Continuity()
    elif profile == "v09":
        from melds import ClaimInventory

        state = ClaimInventory()
    elif profile == "v08":
        from action_memory import Inventory

        state = Inventory()
    elif profile in ("v06", "v07"):
        state = Ledger()
    else:
        raise ValueError("未知回放版本")
    ms = -1
    segment = 1
    with tracks.open() as src, dest.open("x") as fp:
        for i, line in enumerate(src):
            r = json.loads(line)
            validate_row(r, i, ms, segment)
            ms, segment = r["t_ms"], r["segment"]
            if profile in profiles_from("v08"):
                memory = state.step(r)
                if profile in ("v18", "v182"):
                    memory = turns.step(dict(r, memory=memory))["memory"]
                    if profile == "v182":
                        memory = review.step(dict(r, memory=memory))["memory"]
                items = memory["items"]
                if (
                    memory != r.get("memory")
                    or len({t["id"] for t in items}) != len(items)
                    or any(
                        not t["code"]
                        or t["ms"] > ms
                        or t["frame"] > i
                        or (t["zone"] == "hand" and t["seat"] != 0)
                        for t in items
                    )
                    or any(
                        c.get("reported_ms") != ms
                        for c in r["changes"]
                        if c["kind"] == "discard"
                    )
                ):
                    raise ValueError(f"记忆来源或动作报出时间不符 #{i}")
                record = {
                    k: r[k] for k in ("frame", "t_ms", "segment", "reset", "changes")
                }
                record.update(memory)
                print(
                    json.dumps(record, separators=(",", ":"), allow_nan=False), file=fp
                )
                continue
            if "memory" in r:
                raise ValueError("观测与回放版本不符")
            items = state.step(r)
            stale = sum(t["ms"] < ms for t in items)
            pending = sum(
                1 for t in r["tiles"] if usable(t) and t["id"] not in state.stable
            )
            counts = Counter(t["code"] for t in items)
            record = {
                "frame": i,
                "t_ms": ms,
                "segment": segment,
                "reset": r["reset"],
                "items": items,
                "stale": stale,
                "pending": pending,
                "conflict": any(v > 4 for v in counts.values()),
                # Positive evidence never guarantees a complete hand or history.
                "completeness": "unknown",
                "changes": r["changes"],
            }
            print(json.dumps(record, separators=(",", ":"), allow_nan=False), file=fp)
