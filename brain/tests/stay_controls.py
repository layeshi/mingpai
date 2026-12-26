"""Compare V14 with earlier reporting or memory on the same development frames."""

import argparse
import json
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from assessment import saved
from blind import verify
from claim_controls import measure
from dual_reader import DualReader, layout
from moves import MoveInventory
from moving import Moving
from observe import observe
from predict import frames
from river_stay import RiverInventory
from v14 import Observer


class Expiring(RiverInventory):
    def _public(self, entries, confirmed, row):
        self.slots.clear()
        return super()._public(entries, confirmed, row)


def controls(job, earlier, current, caches, total, reader):
    video = job / "video.mp4"
    if (
        verify(video, earlier)["profile"] != "v13"
        or verify(video, current)["profile"] != "v14"
    ):
        raise ValueError("控制试验需要配套的 V13 和 V14 正式预测")
    observer = Observer()
    areas, grip, last = layout(), Moving(), None
    arms = {
        "full": None,
        "no_retention": Expiring(),
        "old_memory": MoveInventory(),
        "old_delivery": RiverInventory(),
        "previous": MoveInventory(),
    }
    history = {k: [] for k in arms}
    plays = {k: [] for k in arms}
    with ExitStack() as stack:
        source = stack.enter_context((earlier / "tracks.jsonl").open())
        target = stack.enter_context((current / "tracks.jsonl").open())
        cache = next(
            (
                d / (job.name + ".jsonl")
                for d in caches
                if (d / (job.name + ".jsonl")).is_file()
            ),
            None,
        )
        raw = stack.enter_context(cache.open()) if cache else None
        for (f, ms, image), a, b in zip(
            frames(video, 1, 0), source, target, strict=True
        ):
            if raw is None:
                last, sample = observe(reader, areas, last, image, ms, f, grip)
            else:
                sample = json.loads(next(raw))
                if (sample["frame"], sample["t_ms"]) != (f, ms):
                    raise ValueError(f"缓存帧错位 #{f}")
            old = json.loads(a)
            new = observer.step(sample, image, reader)
            if new != json.loads(b):
                raise ValueError(f"完整流程与 V14 隔离预测不符 #{f}")
            for k, arm in arms.items():
                observed = old if k in ("old_delivery", "previous") else new
                state = arm.step(observed) if arm else observed["memory"]
                if k == "previous" and state != old["memory"]:
                    raise ValueError(f"旧版库存与 V13 隔离预测不符 #{f}")
                history[k].append(state["items"])
                plays[k].extend(
                    dict(e, frame=f, segment=observed["segment"])
                    for e in observed["changes"]
                    if e["kind"] == "discard"
                )
                total.setdefault(k, Counter())["conflict_frames"] += int(
                    state["conflict"]
                )
        if raw is not None and next(raw, None) is not None:
            raise ValueError("缓存存在多余帧")
    if job.parent.name == "checked-clips":
        return None, len(history["full"])
    return measure(job, history, total, plays), len(history["full"])


def main(args):
    walls = set()
    total, clips = {}, {}
    checked = {}
    reader = DualReader()
    try:
        for job in args.jobs:
            earlier = next(
                p / job.name
                for p in args.earlier
                if (p / job.name / "receipt.json").is_file()
            )
            if job.name in checked:
                raise ValueError("重复录像")
            out = clips if job.parent.name == "checked-clips" else total
            wall, n = controls(
                job,
                earlier,
                args.predictions / job.name,
                args.observations,
                out,
                reader,
            )
            if wall is not None:
                if wall in walls:
                    raise ValueError("重复牌墙")
                walls.add(wall)
            checked[job.name] = n
            print(job.name, n, flush=True)
    finally:
        reader.worker.shutdown()
    saved(
        args.out,
        {
            "development": True,
            "games": len(walls),
            "groups": total,
            "clips": len(checked) - len(walls),
            "verified_frames": checked,
        },
    )


if __name__ == "__main__":
    cv2.setNumThreads(2)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", type=Path, nargs="+")
    p.add_argument("--earlier", type=Path, action="append", required=True)
    p.add_argument("--observations", type=Path, action="append", default=[])
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
