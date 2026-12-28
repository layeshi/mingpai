"""Paired V18.2 and V18.3 desktop books. Prediction does not open game metadata."""

import argparse
import csv
import gzip
import json
import subprocess
from collections import Counter
from pathlib import Path

from assessment import ROOT, check_meta, read, saved
from recovery_report import checked, require
from replay_score import HOME, TurnMemory, score_observed
from round_metrics import bag
from turn_score import BATCHES, control
from v182 import RiverEvidence

PRIOR = ROOT / "brain/evidence/vision-turn-order/revision"
CACHES = {
    "validation": "v183/validation",
    **BATCHES,
    "first": "v182/validation",
    "new": "v182/revision",
}
VERSIONS = ("v182", "v183")


def predict(source, legacy=False):
    turns, review = TurnMemory(), RiverEvidence()
    states, emitted, signals = [], [], []
    conflicts = 0
    for n, line in enumerate(source):
        row = json.loads(line)
        if legacy:
            row = review.step(turns.step(row))
        require(row["frame"] == n and row["t_ms"] == n * 200, "观测时间不连续")
        items = row["memory"]["items"]
        require(
            len({t["id"] for t in items}) == len(items)
            and all(t["frame"] <= n and t["ms"] <= row["t_ms"] for t in items),
            "重复编号或提前使用证据",
        )
        states.append([[*k, v] for k, v in bag(items).items()])
        conflicts += row["memory"]["conflict"]
        for e in row["changes"]:
            if e["kind"] == "discard":
                require(e["reported_ms"] == row["t_ms"], "报出时间不符")
                emitted.append(dict(e, segment=row["segment"], t_ms=row["t_ms"]))
        signals.append(
            json.dumps(row, separators=(",", ":")) if legacy else line.decode().rstrip()
        )
    lines = subprocess.check_output(
        ["node", HOME / "continuity_stream.cjs"], input="\n".join(signals), text=True
    ).splitlines()
    decisions = json.loads(lines.pop())
    require(
        decisions["edits"] == 0 and len(lines) == len(states), "自动组更正或帧数不符"
    )
    return {
        "states": states,
        "conflicts": conflicts,
        "emitted": emitted,
        "records": list(map(json.loads, lines)),
        "decisions": decisions,
    }


def score(job, group, data, history=False):
    plan, _, events, _, _ = check_meta(job)
    rule = plan["config"]["rule"]
    viewer = plan["config"]["seat"]
    missing = next(
        (e["code"] for e in events if e["action"] == "LACK" and e["seat"] == viewer), ""
    )
    dec = data["decisions"]
    states = [Counter({tuple(t[:3]): t[3] for t in row}) for row in data["states"]]
    records = [
        dict(frame=r["frame"], **{v: r[v][rule] for v in VERSIONS})
        for r in data["records"]
    ]
    games = []
    for v in VERSIONS:
        obs = ({v: states}, {v: data["conflicts"]}, data["emitted"], records, dec[v])
        games.append(score_observed(job, group, history, obs, (v,)))
    old, new = games
    new["stats"].update(old["stats"])
    new["prior_extras"] = old["extras"]
    new["automatic_edits"] = dec["edits"]
    new["recovered"] = dec["recovered"]
    for key in (
        "exits",
        "previews",
        "links",
        "fourths",
        "restored",
        "reappeared",
        "partial",
    ):
        new[key] = dec[key] if rule == "sc" or key not in ("exits", "previews") else []
    for a, b in zip(old["turns"], new["turns"], strict=True):
        require(a["frame"] == b["frame"], "出牌前帧不符")
        for v, t in zip(VERSIONS, (a, b)):
            valid = int(t.get("wrong") == 0)
            new["stats"][v]["valid"] += valid
            b[v + "_valid"] = valid
            if "reported" in t:
                p = next(
                    p
                    for p in dec[v]
                    if p["frame"] == t["reported"] and p["code"] == t["actual"]
                )
                d = p["candidates"][missing]
                for k in ("pending", "gaps", "restored", "active", "links", "exits"):
                    if d.get(k):
                        b[v + "_" + k] = d[k]
        b["valid"] = b["v183_valid"]
        b["change"] = b["valid"] - b["v182_valid"]
        b.update({k: val for k, val in a.items() if k.startswith("v182_")})
        b.update(
            {
                "prior_" + k: a[k]
                for k in ("reported", "source", "wrong", "best", "blocked")
                if k in a
            }
        )
        b["after_win"] = (
            sum(
                e["action"] in ("HU", "SELF")
                and e["seat"] != viewer
                and e["end"] <= b["frame"] / 5
                for e in events
            )
            if rule == "sc"
            else None
        )
        b["restored_by_confirmation"] = control(dec["v183"], dec["checks"], b, missing)
    return new


def summary(games):
    result = {}
    for area in ("all", "cs", "sc"):
        selected = [g for g in games if area in ("all", g["rule"])]
        if not selected:
            continue
        stats = result[area] = {}
        for v in VERSIONS:
            stats[v] = Counter()
            for g in selected:
                stats[v].update(g["stats"][v])
            s = stats[v]
            stats[v + "_targets"] = {
                key: s[y] > 0 and s[x] * 100 >= minimum * s[y]
                for key, x, y, minimum in (
                    ("position", "exact", "checkpoints", 80),
                    ("river", "river_exact", "river_points", 93),
                    ("hand", "hand_exact", "hand_points", 75),
                    ("meld", "meld_exact", "meld_points", 70),
                    ("clear", "right", "clear", 95),
                    ("pre", "exact_pre", "plays", 85),
                    ("record", "hand_record", "plays", 70),
                    ("coverage", "valid", "plays", 65),
                )
            }
            stats[v + "_targets"].update(
                no_conflicts=not s["conflicts"],
                safe_record=bool(s["unpaused"]) and not s["unsafe"],
                valid_inputs=bool(s["comparisons"]) and not s["wrong"],
            )
        turns = [t for g in selected for t in g["turns"]]
        for n in range(3) if area == "sc" else []:
            sub = [t for t in turns if t["after_win"] == n]
            stats["after_" + str(n)] = [
                sum(t[v + "_valid"] for t in sub) for v in VERSIONS
            ] + [len(sub)]
        for k, change in [("gained", 1), ("lost", -1)]:
            stats[k] = [[t["seed"], t["frame"]] for t in turns if t["change"] == change]
        top = max(selected, key=lambda g: sum(t["change"] for t in g["turns"]))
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
    for group in ("rounds", "repeat", "regular", "stress"):
        selected = [
            g
            for g in games
            if (g["group"] != "stress" if group == "regular" else g["group"] == group)
        ]
        if not selected:
            continue
        groups[group] = summary(selected)
        s = groups[group]["all"]
        print(
            out.name,
            group,
            *[
                [s[v][k] for k in ("plays", "valid", "wrong", "unsafe", "unmatched")]
                for v in VERSIONS
            ],
            s["without_top"],
            "lost",
            s["lost"],
            flush=True,
        )
    saved(out / "results.json", groups)
    rows = [t for g in games for t in g["turns"]]
    with (out / "plays.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for t in rows for k in t))
        )
        w.writeheader()
        w.writerows(rows)


def regression(batch, out):
    games = []
    archive = (
        ROOT / "brain/evidence/vision-continuity" if batch == "validation" else PRIOR
    )
    for before in read(archive / batch / "games.json"):
        clip = before["clip"]
        root = ROOT / "build" / CACHES[batch]
        job = root / before["group"] / clip
        legacy = batch in BATCHES
        version = "v17" if legacy else "v182"
        src = root / "sealed" / ("current" if batch == "history" else version) / clip
        receipt = checked(job / "video.mp4", src, version)
        if batch == "validation":
            proof = read(archive / batch / "predictions.json")
            pair = next(p for p in proof["pairs"] if p["clip"] == clip)
            require(
                receipt["output"] == pair["observations"]
                and receipt["input"] == pair["input"],
                "首轮观测不符",
            )
        with gzip.open(src / "tracks.jsonl.gz") as stream:
            data = predict(stream, legacy)
        g = score(job, before["group"], data, batch == "history")
        require(
            g["stats"]["v182"] == before["stats"]["v182"]
            and g["wall"] == before["wall"],
            "基线变化 " + clip,
        )
        for a, b in zip(before["turns"], g["turns"], strict=True):
            require(
                a["frame"] == b["frame"]
                and all(
                    a.get(("prior_" if batch == "validation" else "") + k)
                    == b.get("prior_" + k)
                    for k in ("reported", "source", "wrong", "best", "blocked")
                ),
                "基线逐手变化 " + clip,
            )
        games.append(g)
    report(out, games)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch", choices=CACHES)
    p.add_argument("out", type=Path)
    regression(**vars(p.parse_args()))
