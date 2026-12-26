"""Explain why an announced discard did or did not need a memory extension."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from assessment import read, saved
from blind import verify
from river_stay import RiverInventory


def inspect(job, predictions):
    if verify(job / "video.mp4", predictions).get("profile") != "v14":
        raise ValueError("需要 V14 正式预测")
    attempts = {}
    reports = 0

    class Observed(RiverInventory):
        def _retire(self, row, i, why):
            attempts[self.slots[i].play["frame"]]["end"] = why
            super()._retire(row, i, why)

    inventory = Observed()
    with (predictions / "tracks.jsonl").open() as fp:
        for f, line in enumerate(fp):
            row = json.loads(line)
            if row["reset"]:
                for slot in inventory.slots.values():
                    attempts[slot.play["frame"]]["end"] = "reset"
            if inventory.step(row) != row["memory"]:
                raise ValueError(f"库存复算不一致 #{f}")
            reports += sum(e["kind"] == "discard" for e in row["changes"])
            for slot in inventory.slots.values():
                start = slot.play["frame"]
                if start == f:
                    attempts[f] = {
                        "frame": f,
                        "id": slot.play["id"],
                        "end": "round_end",
                        "oldest_ms": 0,
                        "extended": False,
                    }
                record = attempts[start]
                record["reads"] = len(slot.reads)
                record["next_frame"] = slot.following
                record["extended"] |= slot.extended
                record["oldest_ms"] = max(
                    record["oldest_ms"], row["t_ms"] - slot.latest["ms"]
                )
    rows = list(attempts.values())
    return {
        "seed": read(job / "plan.json")["config"]["seed"],
        "reports": reports,
        "candidates": rows,
    }


def run(jobs, predictions, out):
    data = [
        inspect(j.parent, predictions / j.parent.name)
        for j in sorted(jobs.glob("*/video.mp4"))
    ]
    rows = [u for r in data for u in r["candidates"]]
    confirmed = [u for u in rows if u["next_frame"] is not None]
    stats = {
        "reports": sum(r["reports"] for r in data),
        "started": len(rows),
        "at_least_three_reads": sum(u["reads"] >= 3 for u in rows),
        "confirmed": len(confirmed),
        "confirmed_end": Counter(u["end"] for u in confirmed),
        "oldest_confirmed_ms": max((u["oldest_ms"] for u in confirmed), default=None),
        "extended": sum(u["extended"] for u in rows),
    }
    saved(out, {"stats": stats, "games": data})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("jobs", "predictions", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
