"""Replay frozen V12 observations with one V13 memory or reporting check removed."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from assessment import saved
from blind import verify
from claim_controls import measure
from moves import MoveInventory
from packs import PackInventory
from river_review import RiverReview


class FreeSeats(MoveInventory):
    def _observe(self, row, entries):
        super()._observe(row, entries)
        return entries


class NoTransfers(MoveInventory):
    def _eligible(self, *args):
        return None


class NoHandAdjustment(MoveInventory):
    _own = PackInventory._own


class NoDedup(MoveInventory):
    def _public(self, entries, confirmed, row):
        public = super()._public(entries, confirmed, row)
        return public + [
            e["removed"] for e in self.notes if e["kind"] == "pack_reacquired"
        ]


def controls(job, earlier, current, total):
    video = job / "video.mp4"
    if (
        verify(video, earlier)["profile"] != "v12"
        or verify(video, current)["profile"] != "v13"
    ):
        raise ValueError("控制试验需要配套的 V12 和 V13 正式预测")
    arms = {
        "full": MoveInventory(),
        "free_seats": FreeSeats(),
        "no_count_moves": NoTransfers(),
        "no_hand_adjustment": NoHandAdjustment(),
        "no_dedup": NoDedup(),
        "old_delivery": MoveInventory(),
    }
    history = {k: [] for k in arms}
    plays = {k: [] for k in arms}
    delivery = RiverReview()
    with (
        (earlier / "tracks.jsonl").open() as src,
        (current / "tracks.jsonl").open() as dest,
    ):
        for f, (line, ref) in enumerate(zip(src, dest, strict=True)):
            raw = json.loads(line)
            row = json.loads(line)
            delivery.step(row)
            for k, arm in arms.items():
                observed = raw if k == "old_delivery" else row
                state = arm.step(observed)
                if k == "full" and dict(row, memory=state) != json.loads(ref):
                    raise ValueError(f"与隔离推理不一致 #{f}")
                history[k].append(state["items"])
                plays[k].extend(
                    dict(e, frame=f, segment=row["segment"])
                    for e in observed["changes"]
                    if e["kind"] == "discard"
                )
                total.setdefault(k, Counter())["conflict_frames"] += int(
                    state["conflict"]
                )
    return measure(job, history, total, plays)


def main(args):
    walls = set()
    total = {}
    for job in args.jobs:
        earlier = next(
            p / job.name
            for p in args.earlier
            if (p / job.name / "receipt.json").is_file()
        )
        wall = controls(job, earlier, args.predictions / job.name, total)
        if wall in walls:
            raise ValueError("重复牌墙")
        walls.add(wall)
        print(job.name, flush=True)
    saved(args.out, {"development": True, "games": len(walls), "groups": total})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=Path, nargs="+")
    parser.add_argument("--earlier", type=Path, action="append", required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
