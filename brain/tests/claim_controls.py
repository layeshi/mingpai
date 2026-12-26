"""Remove one observation stage at a time on development video. Never used by the observer."""

import argparse
import copy
import json
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1] / "vision/tiles"
sys.path.insert(0, str(ROOT))
from assessment import check_meta, references, saved
from blind import verify
from discards import score_discards
from dual_reader import DualReader, layout
from moving import Moving
from observe import observe
from predict import frames
from round_metrics import MELDS, bag, checkpoints, claim, score_state, side
from v09 import Observer


def skip(*_):
    return None


class Control(Observer):
    def __init__(self, mode):
        self.mode = mode
        super().__init__()

    def reset(self):
        super().reset()
        if self.mode == "no_claim_gate":
            self.inventory._claims = skip
        if self.mode == "no_votes":
            self.votes.step = skip
        if self.mode == "no_zoom":
            self.focus.step = skip
        if self.mode == "no_opening":
            self.inventory.opening.step = skip


class Shared(Observer):
    """Reuse the same image, motion and landing observations across all arms."""

    def __init__(self):
        self.arms = {
            k: Control(k)
            for k in ("no_claim_gate", "no_votes", "no_zoom", "no_opening", "full")
        }
        super().__init__()

    def reset(self):
        super().reset()
        for arm in self.arms.values():
            arm.reset()

    def finish(self, row, hints, image=None, reader=None):
        return {
            key: arm.finish(copy.deepcopy(row), hints, image, reader)
            for key, arm in self.arms.items()
        }


class IdentityControls:
    """Share the frozen detector but fork before any V10 event or identity decision."""

    def __init__(self):
        from continuity import Continuity
        from v10 import Observer as RiverObserver

        class NoCountAdjustment(Continuity):
            def _own(self, entries, confirmed, public, row):
                self.withdrawal = None
                return super()._own(entries, confirmed, public, row)

        class Control(RiverObserver):
            def reset(self):
                super().reset()
                if self.mode == "no_relink":
                    self.gate.links._associate = skip
                if self.mode == "no_hand_count":
                    self.inventory = NoCountAdjustment()

            def step(self, raw, image=None, reader=None):
                if self.mode == "no_rapid":
                    # Only disable the extra publication branch. Keep seat review,
                    # reveal suppression and the V08 delayed reports.
                    self.gate.published.clear()
                return super().step(raw, image, reader)

            def __init__(self, mode):
                self.mode = mode
                super().__init__()

        self.arms = {
            key: Control(key)
            for key in ("full", "no_rapid", "no_relink", "no_hand_count")
        }

    def step(self, raw, image, reader):
        return {
            key: arm.step(copy.deepcopy(raw), image, reader)
            for key, arm in self.arms.items()
        }


class ReviewControls(IdentityControls):
    """Separate the source check, candidate handling and small-face re-reading."""

    def __init__(self):
        from river import RiverGate
        from settling import Settling
        from v11 import Observer as ReviewObserver

        class PriorCandidates(Settling):
            def _observe(self, row, scores):
                self._sources(row)
                self._screen(row)
                return RiverGate._observe(self, row, scores)

        class Control(ReviewObserver):
            def __init__(self, mode):
                self.mode = mode
                super().__init__()

            def reset(self):
                super().reset()
                if self.mode == "prior_candidates":
                    self.gate = PriorCandidates()
                if self.mode == "no_source_check":
                    self.gate._screen = skip
                if self.mode == "no_probe":
                    self.gate.links._read = skip

        self.arms = {
            key: Control(key)
            for key in ("full", "no_source_check", "prior_candidates", "no_probe")
        }


class PackControls(IdentityControls):
    """Run all arms on the same MP4 frames, checking the full arm against blind inference."""

    def __init__(self):
        from continuity import Continuity
        from live_review import StreamSettling
        from packs import PackInventory
        from v12 import Observer as PackObserver

        class NoPacks(PackInventory):
            _public = Continuity._public

        class NoHandRecovery(PackInventory):
            _own = Continuity._own

        class PreviousGate(StreamSettling):
            remember = staticmethod(skip)

        class Control(PackObserver):
            def __init__(self, mode):
                self.mode = mode
                super().__init__()

            def reset(self):
                super().reset()
                if self.mode == "no_packs":
                    self.inventory = NoPacks()
                if self.mode == "no_hand_recovery":
                    self.inventory = NoHandRecovery()
                if self.mode == "no_strip":
                    self.strips.step = skip
                if self.mode == "no_distant":
                    self.reread.step = skip
                if self.mode == "prior_landings":
                    self.gate = PreviousGate()

        self.arms = {
            key: Control(key)
            for key in (
                "full",
                "no_packs",
                "no_hand_recovery",
                "no_strip",
                "no_distant",
                "prior_landings",
            )
        }


def predictions(job, source, caches, version="v09", plays=None):
    video = job / "video.mp4"
    if verify(video, source).get("profile") != version:
        raise ValueError(f"需提供 {version.upper()} 正式预测")
    cached = next(
        (
            p / (job.name + ".jsonl")
            for p in caches
            if (p / (job.name + ".jsonl")).is_file()
        ),
        None,
    )
    frontend = {
        "v09": Shared,
        "v10": IdentityControls,
        "v11": ReviewControls,
        "v12": PackControls,
    }[version]()
    history = {k: [] for k in frontend.arms}
    reader = DualReader()
    prev = None
    areas = layout()
    grip = Moving()
    try:
        with ExitStack() as files:
            original = files.enter_context((source / "tracks.jsonl").open())
            old = files.enter_context(cached.open()) if cached else None
            for (f, ms, im), line in zip(frames(video, 1, 0), original, strict=True):
                if old is None:
                    prev, raw = observe(reader, areas, prev, im, ms, f, grip)
                else:
                    raw = json.loads(next(old))
                    if (raw["frame"], raw["t_ms"]) != (f, ms):
                        raise ValueError(f"缓存帧错位 #{f}")
                result = frontend.step(raw, im, reader)
                if result["full"] != json.loads(line):
                    raise ValueError(f"完整流程与隔离推理结果不符 #{f}")
                for k, r in result.items():
                    history[k].append(r["memory"]["items"])
                    if plays is not None:
                        plays.setdefault(k, []).extend(
                            dict(e, frame=f, segment=r["segment"])
                            for e in r["changes"]
                            if e["kind"] == "discard"
                        )
            if old is not None and next(old, None) is not None:
                raise ValueError("缓存帧数不符")
    finally:
        reader.worker.shutdown()
    return history


def measure(job, history, total, plays=None):
    plan, spec, events, wall, full = check_meta(job, development=True)
    if not full:
        raise ValueError("控制试验只接收整盘")
    viewer = plan["config"]["seat"]
    points = checkpoints(events, spec["format"][2], spec["frames"])
    if plays is not None:
        fps = spec["format"][2]
        n = spec["frames"]
        refs = [
            dict(a, seat=side(a["seat"], viewer))
            for a in references(job)
            if a["time"] <= (n - 1) / fps and (a["until"] <= n / fps or a["seen"] >= 2)
        ]
        for key, events_seen in plays.items():
            counts, _ = score_discards(refs, events_seen)
            total[key].update({"discard_" + k: v for k, v in counts.items()})
            delivered, _ = score_discards(
                refs, [dict(e, t_ms=e["reported_ms"]) for e in events_seen]
            )
            total[key]["delivered_correct"] += delivered["visible_correct"]
    with (job / "frames.jsonl").open() as labels:
        for f, (line, _) in enumerate(zip(labels, history["full"], strict=True)):
            action = points.get(f)
            if not action:
                continue
            truth = [
                dict(t, seat=side(t["seat"], viewer)) for t in json.loads(line)["tiles"]
            ]
            expected = bag(truth)
            for key, memory in history.items():
                observed = bag(memory[f])
                score = score_state(expected, observed)
                counts = total[key]
                counts.update(score)
                if (
                    action["action"] in MELDS
                    and action.get("source", action["seat"]) != action["seat"]
                ):
                    info = claim(action, viewer, truth, expected, observed, {})
                    counts["claims"] += 1
                    counts["meld_complete"] += int(info["meld_complete"])
                    counts["left_behind"] += int(info["extra_in_river"] > 0)
                if action["action"] == "SWAP":
                    counts["exchanges"] += 1
                    counts["exchange_exact"] += score["hand_exact"]
                    counts["exchange_excess"] += score["hand_excess"]
                    counts["exchange_missing"] += score["hand_missing"]
    return wall


def main(args):
    cv2.setNumThreads(3)
    walls = set()
    total = {}
    for job in args.jobs:
        plays = {} if args.v12 or args.v11 else None
        history = predictions(
            job,
            args.predictions / job.name,
            args.observations,
            "v12" if args.v12 else "v11" if args.v11 else "v10" if args.v10 else "v09",
            plays,
        )
        for key in history:
            total.setdefault(key, Counter())
            if args.v10 or args.v11 or args.v12:
                total[key]["conflict_frames"] += sum(
                    max(Counter(t["code"] for t in items).values(), default=0) > 4
                    for items in history[key]
                )
        wall = measure(job, history, total, plays)
        if wall in walls:
            raise ValueError("牌墙重复")
        walls.add(wall)
        print(job.name, flush=True)
    saved(args.out, {"development": True, "games": len(walls), "groups": total})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--v10", action="store_true")
    group.add_argument("--v12", action="store_true")
    group.add_argument("--v11", action="store_true")
    parser.add_argument("jobs", type=Path, nargs="+")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument(
        "--observations",
        type=Path,
        action="append",
        default=[],
        help="可选的观测缓存目录，完整流程仍须逐帧与隔离推理比对",
    )
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
