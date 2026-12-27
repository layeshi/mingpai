"""Offline paired replay and one-feature-at-a-time controls on previously seen games."""

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from action_audit import delivery, provenance
from assessment import assess, read, saved
from blind import digest, verify
from claim_audit import scores
from claim_controls import measure
from reconcile import ReconciledInventory
from reconcile_audit import inspect, require
from reconcile_report import difference
from river_stay import RiverInventory


class Control(ReconciledInventory):
    def __init__(self, bypass):
        self.bypass = bypass
        super().__init__()

    def _own(self, entries, confirmed, public, row):
        if self.bypass == "strip":
            return RiverInventory._own(self, entries, confirmed, public, row)
        return super()._own(entries, confirmed, public, row)

    def _isolated(self, row, public):
        if self.bypass != "isolated":
            super()._isolated(row, public)

    def step(self, row):
        # Inventory.reset reconstructs the state. Use a fresh instance for
        # each segment and trace reset rows as the first observation.
        if row["reset"]:
            self.__init__(self.bypass)
            row = dict(row, reset=False)
        if self.bypass == "departure":
            self.departure.step = lambda row, public: None
        if self.bypass == "anchored":
            self.occupied.check = lambda row, anchors, public: {}
        return super().step(row)


def controls(job, old, new):
    arms = {
        "v14": None,
        "v15": None,
        "v14_observations": ReconciledInventory(),
        "v14_memory": RiverInventory(),
    }
    for label in ("strip", "isolated", "departure", "anchored"):
        arms["no_" + label] = Control(label)
    counts = {k: Counter() for k in arms}
    history = {k: [] for k in arms}
    events = {k: [] for k in arms}
    with (old / "tracks.jsonl").open() as a, (new / "tracks.jsonl").open() as b:
        for left, right in zip(a, b, strict=True):
            first, last = json.loads(left), json.loads(right)
            for k, arm in arms.items():
                r = first if k in ("v14", "v14_observations") else last
                state = arm.step(r) if arm else r["memory"]
                history[k].append(state["items"])
                counts[k]["conflict_frames"] += int(state["conflict"])
                events[k].extend(
                    dict(e, frame=r["frame"], segment=r["segment"])
                    for e in r["changes"]
                    if e["kind"] == "discard"
                )
    history["full"] = history.pop("v15")
    counts["full"] = counts.pop("v15")
    events["full"] = events.pop("v15")
    measure(job, history, counts, events)
    counts["v15"] = counts.pop("full")
    return counts


def baseline(old, job, report):
    record = read(report / "receipt.json")
    require(
        verify(job / "video.mp4", old) == record and record["profile"] == "v14",
        "旧版来源不一致",
    )
    hashes = read(report / "checksums.json")
    require(
        all(digest(job / n) == v for n, v in hashes["source"].items()), "旧版标注已变"
    )
    require(
        all(
            digest(report / n) == hashes["results"][n]
            for n in ("report.json", "ledger.jsonl")
        ),
        "旧版评分已变",
    )
    return read(report / "report.json")


def stats(report, folder):
    with (folder / "ledger.jsonl").open() as fp:
        actual = delivery(report, map(json.loads, fp))["at_report"]
    return {
        "state": report["state"]["counts"],
        "delivered": actual,
        "claims": scores(report),
    }


def compare(job, old, new, original):
    x = baseline(old, job, original)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "review"
        y = assess(job, new, folder, require_full=x["full"], development=True)
        result = difference(x, y)
        result["frames"] = x["frames"]
        result["wall"] = y["wall"]
        result["full"] = y["full"]
        with (
            (new / "tracks.jsonl").open() as tracks,
            (folder / "ledger.jsonl").open() as ledger,
        ):
            result["sources"] = provenance(tracks, map(json.loads, ledger), True, True)
        result["receipt"] = read(new / "receipt.json")["output"]
        result["v14"] = stats(x, original)
        result["v15"] = stats(y, folder)
        result["transfers"] = inspect(job, old, new, y)
        if y["full"]:
            arms = controls(job, old, new)
            for k in ("v14", "v15"):
                for metric, n in result[k]["state"].items():
                    require(arms[k][metric] == n, "控制试验局面不符 " + metric)
                require(
                    arms[k]["delivered_correct"]
                    == result[k]["delivered"]["visible_correct"],
                    "报出时间不符",
                )
            result["controls"] = {
                k: {
                    n: v[n]
                    for n in (
                        "river_exact",
                        "hand_exact",
                        "meld_exact",
                        "exact",
                        "conflict_frames",
                        "delivered_correct",
                        "discard_extra",
                        "left_behind",
                        "meld_complete",
                    )
                }
                for k, v in arms.items()
            }
        return result


def count_all(parts):
    # Keep zeros in the published report, especially the conflict denominator.
    result = Counter()
    for part in parts:
        result.update(part)
    return result


def aggregate(rows):
    require(
        len({r["wall"] for r in rows}) == len(rows)
        and len({r["full"] for r in rows}) == 1,
        "历史数据混入重复牌墙或混算短片",
    )
    out = {"games": len(rows), "frames": sum(r["frames"] for r in rows)}
    for k in ("v14", "v15"):
        out[k] = {m: count_all(r[k][m] for r in rows) for m in rows[0][k]}
    out["changes"] = {
        field: sum((Counter(r["points"][field]["totals"]) for r in rows), Counter())
        for field in rows[0]["points"]
    }
    out["transfers"] = count_all(r["transfers"]["counts"] for r in rows)
    if rows[0]["full"]:
        out["controls"] = {
            k: count_all(r["controls"][k] for r in rows) for k in rows[0]["controls"]
        }
    return out


def bundles(build, previous):
    for index in range(14, 4, -1):
        group = f"v{index:02}/rounds" if index >= 6 else "v06/checked-clips"
        old = build / "v14" / ("current" if index == 14 else "replay")
        earlier = (
            previous
            if index == 14
            else build / "v14" / (group.replace("/", "-") + "-regression")
        )
        for f in sorted(earlier.glob("*/report.json")):
            clip = read(f)["clip"]
            yield build / group / clip, old / clip, f.parent


def finish(output, records):
    rounds = [r for r in records if r["full"]]
    clips = [r for r in records if not r["full"]]
    require((len(rounds), len(clips)) == (36, 4), "需要 36 盘整局和 4 段短片")
    saved(
        output / "development.json",
        {"development": True, "rounds": aggregate(rounds), "clips": aggregate(clips)},
    )
    saved(output / "development-pairs.json", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--build", type=Path, default=Path("build"))
    p.add_argument(
        "--previous", type=Path, default=Path("outputs/vision-rivers/current")
    )
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    finish(
        args.output,
        [
            compare(j, old, args.predictions / j.name, report)
            for j, old, report in bundles(args.build, args.previous)
        ],
    )
