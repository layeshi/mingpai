"""V18.1 vs V18.2. Lock both books and all decision branches before opening answers."""

import argparse
import csv
import gzip
import json
import subprocess
from collections import Counter
from pathlib import Path

from assessment import ROOT, check_meta, read, saved
from recovery_report import checked, require
from replay_score import HOME, TurnMemory, compact, score_observed
from round_metrics import bag
from v182 import RiverEvidence

ARCHIVE = ROOT / "brain/evidence/vision-replay/revision"
BATCHES = {"history": "v17", "known": "v18", "independent": "v18-safety"}
VERSIONS = ("v181", "v182")


def predict(source, direct=None, historical=False):
    turns, review = TurnMemory(), RiverEvidence()
    signals, emitted = [], []
    states, over = {v: [] for v in VERSIONS}, Counter()
    updates = []
    for n, line in enumerate(source):
        base = json.loads(line)
        if historical:
            base = turns.step(base)
        require(base["frame"] == n and base["t_ms"] == 200 * n, "观测时间不连续")
        candidate = review.step(base)
        if direct is not None:
            require(candidate == json.loads(next(direct)), "两版的基础观测不同")
        for v, row in zip(VERSIONS, (base, candidate)):
            items = row["memory"]["items"]
            require(
                len({t["id"] for t in items}) == len(items)
                and all(t["frame"] <= n and t["ms"] <= row["t_ms"] for t in items),
                "重复或提前使用证据",
            )
            states[v].append([[*k, count] for k, count in bag(items).items()])
            over[v] += row["memory"]["conflict"]
        old = compact(base)
        old["tiles"] = base["tiles"]
        for e in old["changes"]:
            require(e["reported_ms"] == base["t_ms"], "弃牌时间不符")
            emitted.append(dict(e, segment=base["segment"], t_ms=base["t_ms"]))
        updates.extend(
            u
            for u in candidate["memory"]["updates"]
            if u["kind"] in ("group_box", "distinct_landing")
        )
        signals.append(
            json.dumps(
                {
                    "base": old,
                    "changes": base["changes"],
                    "memory": candidate["memory"],
                },
                separators=(",", ":"),
            )
        )
    if direct is not None:
        require(not next(direct, None), "候选帧数异常")
    lines = subprocess.check_output(
        ["node", HOME / "turn_stream.cjs"], input="\n".join(signals), text=True
    ).splitlines()
    decisions = json.loads(lines.pop())
    require(len(lines) == len(signals), "牌谱帧数不符")
    return {
        "states": states,
        "over": over,
        "emitted": emitted,
        "records": list(map(json.loads, lines)),
        "decisions": decisions,
        "updates": updates,
    }


def control(plays, checks, detail, missing):
    """Score a confirmation only when the restored view is identical to a valid automatic view."""
    if not missing or not detail.get("valid"):
        return []

    def branch(seq):
        return next(
            p["candidates"][missing]
            for p in seq
            if p["frame"] == detail["reported"] and p["code"] == detail["actual"]
        )

    target = branch(plays)
    result = []
    for check in checks:
        if "error" in check or check["frame"] > detail["source"]:
            continue
        got = branch(check["confirmed"])
        if (
            not branch(check["disabled"]).get("view")
            and got.get("view") == target["view"]
            and got["frame"] == target["frame"]
        ):
            result.append(check["frame"])
    return result


def score(job, group, data, history=False):
    plan, _, events, _, _ = check_meta(job)
    viewer = plan["config"]["seat"]
    rule = plan["config"]["rule"]
    missing = next(
        (e["code"] for e in events if e["action"] == "LACK" and e["seat"] == viewer), ""
    )
    records = [
        {"frame": r["frame"], "v181": r["v181"], "v182": r[rule]}
        for r in data["records"]
    ]
    states = {
        v: [Counter({tuple(t[:3]): t[3] for t in row}) for row in seq]
        for v, seq in data["states"].items()
    }
    dec = data["decisions"]
    games = []
    for v in VERSIONS:
        observations = (states, data["over"], data["emitted"], records, dec[v])
        games.append(score_observed(job, group, history, observations, (v,)))
    old, new = games
    new["stats"].update(old["stats"])
    new["prior_extras"] = old["extras"]
    new["exits"] = dec["reveals"] if rule == "sc" else []
    new["links"] = dec["links"]
    new["review"] = data["updates"]
    new["manual_edits"] = dec["manualEdits"]
    require(new["manual_edits"] == 0, "自动组混入人工更正")
    for first, last in zip(old["turns"], new["turns"], strict=True):
        require(first["frame"] == last["frame"], "决策帧不一致")
        last["after_win"] = (
            sum(
                e["action"] in ("SELF", "HU")
                and e["seat"] != viewer
                and e["end"] <= last["frame"] / 5
                for e in events
            )
            if rule == "sc"
            else None
        )
        for v, t in zip(VERSIONS, (first, last)):
            valid = int(t.get("wrong") == 0)
            new["stats"][v]["valid"] += valid
            last[v + "_valid"] = valid
            if "reported" in t:
                p = next(
                    p
                    for p in dec[v]
                    if p["frame"] == t["reported"] and p["code"] == t["actual"]
                )
                d = p["candidates"][missing]
                for k in ("gaps", "pending", "exits", "active", "links"):
                    if d.get(k):
                        last[v + "_" + k] = d[k]
        last.update({k: v for k, v in first.items() if k.startswith("v181_")})
        last.update(
            {
                "prior_" + k: v
                for k, v in first.items()
                if not k.startswith("v181_")
                and k not in ("group", "seed", "frame", "anchor", "actual", "rule")
            }
        )
        last["valid"] = last["v182_valid"]
        last["restored_by_confirmation"] = control(
            dec["v182"], dec["checks"], last, missing
        )
    return new


def summary(games):
    result = {}
    for area in ("all", "cs", "sc"):
        selected = [g for g in games if area in (g["rule"], "all")]
        if not selected:
            continue
        stats = result[area] = {}
        for v in VERSIONS:
            s = stats[v] = Counter()
            for g in selected:
                s.update(g["stats"][v])
            stats[v + "_targets"] = {
                k: s[y] > 0 and s[x] * 100 >= n * s[y]
                for k, x, y, n in (
                    ("position", "exact", "checkpoints", 80),
                    ("river", "river_exact", "river_points", 93),
                    ("hand", "hand_exact", "hand_points", 75),
                    ("meld", "meld_exact", "meld_points", 70),
                    ("clear", "right", "clear", 95),
                    ("pre", "exact_pre", "plays", 85),
                    ("record", "hand_record", "plays", 70),
                )
            }
            stats[v + "_targets"].update(
                no_conflicts=not s["conflicts"],
                safe_record=bool(s["unpaused"]) and not s["unsafe"],
                valid_inputs=bool(s["comparisons"]) and not s["wrong"],
            )
        turns = [t for g in selected for t in g["turns"]]
        if area == "sc":
            for n in range(3):
                subset = [t for t in turns if t["after_win"] == n]
                stats["after_" + str(n)] = [
                    sum(t[v + "_valid"] for t in subset) for v in VERSIONS
                ] + [len(subset)]
        delta = lambda g: g["stats"]["v182"]["valid"] - g["stats"]["v181"]["valid"]
        top = max(selected, key=delta)
        stats["without_top"] = [
            top["seed"],
            *[stats[v]["valid"] - top["stats"][v]["valid"] for v in VERSIONS],
            len(turns) - len(top["turns"]),
        ]
    return result


def report(out, games):
    out.mkdir(parents=True, exist_ok=False)
    saved(out / "games.json", games)
    groups = {}
    for key in ("regular", "stress"):
        selected = [g for g in games if (g["group"] == "stress") == (key == "stress")]
        if selected:
            groups[key] = summary(selected)
    saved(out / "results.json", groups)
    rows = [t for g in games for t in g["turns"]]
    with (out / "plays.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)
    for key, areas in groups.items():
        for area, s in areas.items():
            print(
                out.name,
                key,
                area,
                *[
                    [
                        s[v][k]
                        for k in (
                            "plays",
                            "valid",
                            "wrong",
                            "unsafe",
                            "unmatched",
                            "hand_record",
                            "river_exact",
                        )
                    ]
                    for v in VERSIONS
                ],
                s["without_top"],
                flush=True,
            )


def regression(batch, out):
    root = ROOT / "build" / BATCHES[batch]
    games = []
    for original in read(ARCHIVE / batch / "games.json"):
        clip = original["clip"]
        job = root / original["group"] / clip
        src = root / "sealed" / ("current" if batch == "history" else "v17") / clip
        checked(job / "video.mp4", src, "v17")
        with gzip.open(src / "tracks.jsonl.gz") as fp:
            data = predict(fp, historical=True)
        g = score(job, original["group"], data, batch == "history")
        base = dict(g["stats"]["v181"])
        base.pop("valid")
        require(
            g["wall"] == original["wall"] and base == original["stats"]["v18"],
            f"旧版复算不一致 {clip}",
        )
        for before, after in zip(original["turns"], g["turns"], strict=True):
            require(
                all(
                    after.get("prior_" + k) == before.get(k)
                    for k in ("source", "reported", "best", "wrong", "blocked")
                ),
                f"旧版比较不一致 {clip}",
            )
        games.append(g)
    report(out, games)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch", choices=BATCHES)
    p.add_argument("out", type=Path)
    regression(**vars(p.parse_args()))
