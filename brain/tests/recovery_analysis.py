"""Summarise the pre-registered three-version comparisons and the actual stress exposures."""

import argparse
import json
import sys
from itertools import groupby, pairwise
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from assessment import read, saved
from reconcile_audit import require
from reconcile_recovery import intervals
from recovery_audit import VERSIONS, summarize
from recovery_report import GROUPS, RECOVERY, VERIFY, verify_seal
from round_metrics import bag, checkpoints, side


def compare(rows, versions=VERSIONS):
    total = summarize(rows)
    total["areas"] = {
        rule: summarize([r for r in rows if r["rule"] == rule]) for rule in ("cs", "sc")
    }
    fixes = {}
    for n, v in enumerate(versions[:2], 2):
        gains = []
        for r in rows:
            differences = [(p[0], p[-1][0] - p[n][0]) for p in r["points"]]
            gains.append(
                {
                    "seed": r["seed"],
                    "gain": sum(x for _, x in differences),
                    "points": len(differences),
                    "fixed": [f for f, x in differences if x == 1],
                    "lost": [f for f, x in differences if x == -1],
                }
            )
        best = max(g["gain"] for g in gains)
        removed = []
        for g in gains:
            if g["gain"] != best:
                continue
            other = [r for r in rows if r["seed"] != g["seed"]]
            old = sum(r["stats"][v]["exact"] for r in other)
            new = sum(r["stats"][versions[-1]]["exact"] for r in other)
            removed.append(
                {
                    "seed": g["seed"],
                    "remaining": sum(len(r["points"]) for r in other),
                    "old": old,
                    "new": new,
                    "net": new - old,
                }
            )
        fixes[v] = {
            "games": gains,
            "remove_largest": removed,
            "improved_after_removal": all(k["net"] > 0 for k in removed),
        }
    total["comparisons"] = fixes
    gates = {}
    for v in versions:
        c = total["stats"][v]
        gates[v] = {
            k: c[x] * 100 >= n * c[y]
            for k, x, y, n in (
                ("river", "river_exact", "river_points", 93),
                ("hand", "hand_exact", "hand_points", 75),
                ("meld", "meld_exact", "meld_points", 70),
                ("delivered", "play_visible_correct", "play_visible", 95),
                ("original", "exact", "checkpoints", 65),
                ("goal", "exact", "checkpoints", 80),
            )
        }
        gates[v]["no_overflow"] = c["conflict_frames"] == 0
    total["gates"] = gates
    return total


def challenge(index, job, data, r, study=RECOVERY):
    plan = read(job / "plan.json")
    events = plan["events"]
    fps = r["fps"]
    viewer = plan["config"]["seat"]
    shots = plan.get("glances", [])
    finish = plan["duration"]
    calls = [e for e in events if e["action"] in ("CHI", "PENG")]
    points = checkpoints(events, fps, r["frames"])
    with (job / "frames.jsonl").open() as src:
        frames = [json.loads(line)["tiles"] for line in src]

    def gap(i, a, b):
        seq = [frame[i] for n, frame in enumerate(frames) if a <= n / fps <= b]
        longest = max(
            [
                sum(1 for _ in group)
                for flag, group in groupby(not t["in_frame"] for t in seq)
                if flag
            ],
            default=0,
        )
        return {
            "id": i,
            "samples": len(seq),
            "clear": sum(t["in_frame"] == 80 and t["visible"] >= 64 for t in seq),
            "offscreen": sum(not t["in_frame"] for t in seq),
            "longest_s": longest / fps,
        }

    info = {
        "case": (
            "adjacent_pung",
            "upgrade",
            "second_set",
            "copy_in_hand",
            "chow_turn",
            "copy_in_river",
            "long_turn",
            "swap",
        )[index],
        "seed": r["seed"],
        "wall": r["wall"],
        "glances": shots,
        "trigger_counts": r["trigger_counts"],
    }
    extra = None
    if index == 0 and study == VERIFY:
        from features import CODES

        info["case"] = "far_characters"
        event = next(
            e
            for e in calls
            if side(e["seat"], viewer) == 2
            and e["end"] + 4 < finish
            and any(
                CODES[plan["record"]["wall"][i]] in ("W1", "W2") for i in e["tiles"]
            )
        )
    elif index == 0:
        first, event = next(
            (a, b)
            for a in calls
            for b in calls
            if a["action"] == "PENG"
            and a["seat"] != viewer
            and a["seat"] == b["seat"]
            and a["end"] < b["end"] < finish - 4
        )
        info["first"] = first
        require(not any(e["action"] == "UPGRADE" for e in events), "专项不应出现补杠")
    elif index == 1:
        event = next(
            e for e in events if e["action"] == "UPGRADE" and e["end"] + 4 < finish
        )
    elif index == 2:
        first, event = [e for e in calls if e["seat"] == viewer][:2]
        info["first"] = first
    elif index in (3, 5):

        def copies():
            wall = plan["record"]["wall"]
            for e in calls:
                t = e["end"]
                if t + 4 > finish:
                    continue
                for i, track in enumerate(plan["tracks"]):
                    if i in e["tiles"] or wall[i] != wall[e["tiles"][0]]:
                        continue
                    if any(
                        b <= t
                        and (n + 1 == len(track) or track[n + 1][0] > t + 2)
                        and (
                            zone == "river"
                            if index == 5
                            else zone == "hand" and who == viewer
                        )
                        for n, (_, b, who, zone, *_) in enumerate(track)
                    ):
                        yield e, i

        event, extra = next(copies())
        info["copy"] = gap(extra, event["end"] - 2, event["end"] + 2)
    elif index == 4:
        event = next(
            e
            for e in calls
            if e["action"] == "CHI" and abs(e["time"] - 0.1 - shots[0][0]) < 0.01
        )
        info["before"] = gap(event["tiles"][0], event["time"] - 1, event["time"])
    elif index == 6:
        a, b = shots[0][:2]
        event = next(
            x
            for x, y in pairwise(e for e in events if e["action"] == "PLAY")
            if abs(y["end"] + 1 - a) < 0.01
        )
        info["absence"] = gap(event["tiles"][0], a, b)
    else:
        event = next(e for e in events if e["action"] == "SWAP")
    t = event["end"]
    info["event"] = event
    info["visibility"] = [gap(i, t - 1, t + 4) for i in event["tiles"]]
    n = next((f for f, e in points.items() if e == event), None)
    info["checkpoint"] = n
    info["nearby"] = [
        [u["frame"], u["kind"]]
        for u in r["signals"]
        if event["time"] - 1 <= u["frame"] / fps < t + 8
    ]
    if n is not None:
        truth = [dict(v, seat=side(v["seat"], viewer)) for v in frames[n]]
        expected = bag(truth)
        for sub, v in study.observers.items():
            report = read(data / f"{sub}-{r['rule']}-{r['seed']}.json")
            result = next(p for p in report["state"]["positions"] if p["frame"] == n)
            info[v] = {
                "missing": result["missing"],
                "extra": result["excess"],
                "exact": result["counts"]["exact"],
            }
            if extra is not None:
                tile = truth[extra]
                k = (tile["zone"], tile["seat"], tile["code"])
                folder = job.parent.parent / "sealed" / sub / job.name
                import gzip

                with gzip.open(folder / "tracks.jsonl.gz") as f:
                    memory = json.loads(
                        next(line for idx, line in enumerate(f) if idx == n)
                    )["memory"]
                info[v]["copies"] = {
                    "position": k,
                    "expected": expected[k],
                    "observed": bag(memory["items"])[k],
                }
    return info


def main(root, out, v17=False):
    study = VERIFY if v17 else RECOVERY
    versions = tuple(study.observers.values())
    require(
        verify_seal(root, study)
        == read(out / "prediction-pairs.json")
        == read(root / "sealed-predictions.json"),
        "请先校验全部预测并执行原有评分",
    )
    rows = {}
    sections = {}
    for name in GROUPS:
        data = out / name
        rows[name] = read(data / "checks.json")
        require(len(rows[name]) == 8, "每组需八盘")
        sections[name] = compare(rows[name], versions)
        recovery = {}
        for sub, v in study.observers.items():
            totals = sections[name]["stats"][v]
            published = read(data / (sub + ".json"))
            for label in (
                "checkpoints",
                "exact",
                "hand_exact",
                "river_exact",
                "meld_exact",
                "conflict_frames",
            ):
                require(totals[label] == published["state"][label], "原始评测汇总不符")
            for label in (
                "visible_correct",
                "visible",
                "visible_missed",
                "extra",
                "duplicate",
            ):
                require(
                    totals["play_" + label] == published["delivered"][label],
                    "实际报出时刻计分不符",
                )
            require(
                totals["both"] == published["claims"]["both"], "副露与来源同步计分不符"
            )
            recovery[v] = [
                intervals(read(data / f"{sub}-{r['rule']}-{r['seed']}.json"))
                for r in rows[name]
            ]
        saved(data / "recovery.json", recovery)
    sections["combined"] = compare(rows["rounds"] + rows["repeat"], versions)
    saved(out / "results.json", sections)
    stress = {r["wall"]: r for r in rows["stress"]}
    visible = []
    for i, spec in enumerate(read(study.sources / "splits.json")["groups"]["stress"]):
        r = stress[spec["wall"]]
        visible.append(
            challenge(i, root / "stress" / r["clip"], out / "stress", r, study)
        )
    saved(out / "stress/visibility.json", visible)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--v17", action="store_true")
    main(**vars(cli.parse_args()))
