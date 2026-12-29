"""Archive paired, already-opened development data without videos or raw traces."""

import argparse
import csv
import gzip
import json
from pathlib import Path

from assessment import ROOT, read, saved
from blind import digest
from public_audit import classify, summary
from public_observer import ENABLED
from public_rounds import assess, load_games, reserve

ARCHIVE = ROOT / "brain/evidence/vision-public"


def packed(path, data):
    raw = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    path.write_bytes(gzip.compress(raw.encode(), mtime=0))


def results(folder):
    games = load_games(folder)
    report = read(folder / "summary.json")
    for group in ("regular", "stress"):
        actual = summary([g for g in games if g["group"] == group])
        if json.loads(json.dumps(actual)) != report[group]:
            raise ValueError(f"汇总与分盘结果不一致 {folder}")
    return games, report


def by_turn(games):
    entries = {}
    for g in games:
        for t in g["turns"]:
            key = (g["wall"], t["frame"])
            if key in entries:
                raise ValueError("真实弃牌出现重复")
            entries[key] = (g, t)
    return entries


def save_table(runs, keys):
    controls = by_turn(runs["control"])
    records = [
        ["分组", "盘号", "规则", "座位", "出牌前末帧", "实际弃牌"]
        + [name for k in keys for name in (k + "状态", k + "候选", k + "阻止原因")]
    ]
    rows = []
    for name in keys:
        folder, branch = name.split("/")
        turns = by_turn(runs[folder])
        if turns.keys() != controls.keys():
            raise ValueError("分母不一致")
        rows.append((turns, branch))
    for key, (g, t) in controls.items():
        line = [
            g["group"],
            g["seed"],
            g["rule"] + "-v1",
            g["viewer"],
            t["frame"],
            t["actual"],
        ]
        for data, branch in rows:
            value = data[key][1][branch]
            line.extend((classify(value), value["source"], value["blocked"]))
        records.append(line)
    with (ARCHIVE / "turns.csv").open("w", encoding="utf-8-sig", newline="") as out:
        csv.writer(out, lineterminator="\n").writerows(records)


def publish(root, chosen):
    current = root / chosen
    history = root / (chosen + "-history")
    baseline = root / "control"
    report = {
        "excluded": len(reserve()),
        "chosen": chosen,
        "enabled": sorted(ENABLED),
        "blocked": assess(current, history, baseline),
    }
    runs = {}
    for label in ("control", "occupancy", "meld", "combined"):
        games, report[label] = results(root / label)
        runs[label] = games
    if (
        report[chosen]["modes"] != sorted(ENABLED)
        or report["control"]["modes"]
        or report["occupancy"]["modes"] != ["occupancy"]
        or report["meld"]["modes"] != ["meld"]
        or report["combined"]["modes"] != ["meld", "occupancy"]
    ):
        raise ValueError("消融开关与归档不符")
    games, report["history"] = results(history)
    packed(ARCHIVE / "history.json.gz", games)
    packed(ARCHIVE / "recent.json.gz", runs[chosen])
    keys = [k + "/" + v for k in runs for v in ("control", "source")]
    save_table(runs, keys)
    saved(ARCHIVE / "ablation.json", report)
    for label in ("recent", "history"):
        directory = root / ("manual-" + label)
        group = load_games(directory)
        refs = by_turn(games if label == "history" else runs[chosen])
        attempts = by_turn(group)
        if refs.keys() != attempts.keys() or any(
            refs[k][1]["source"] != attempts[k][1]["auto"] for k in refs
        ):
            raise ValueError("人工试验的起点不同")
        saved(ARCHIVE / (label + "-assisted.json"), read(directory / "summary.json"))
        packed(
            ARCHIVE / (label + "-attempts.json.gz"),
            [
                dict(
                    seed=g["seed"],
                    group=g["group"],
                    wall=g["wall"],
                    modes={
                        k: g[k]["attempts"]
                        for k in ("time1", "time2", "impact1", "impact2")
                    },
                )
                for g in group
            ],
        )
    adaptive = read(root / "adaptive-final.json")
    if (
        adaptive["metadata"]["clip_count"] != 15
        or adaptive["metadata"]["unique_walls"] != 1
    ):
        raise ValueError("短片清单不符")
    packed(ARCHIVE / "adaptive.json.gz", adaptive)
    saved(
        ARCHIVE / "adaptive-summary.json",
        {k: v for k, v in adaptive.items() if k != "clips"},
    )
    saved(ARCHIVE / "policy.json", read(root / "policy.json"))
    saved(
        ARCHIVE / "files.json",
        {
            f.name: digest(f)
            for f in sorted(ARCHIVE.iterdir())
            if f.is_file()
            and f.suffix in (".json", ".gz", ".csv")
            and f.name != "files.json"
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument(
        "--chosen", required=True, choices=("control", "meld", "occupancy", "combined")
    )
    args = cli.parse_args()
    publish(args.root, args.chosen)
