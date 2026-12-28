"""V18 acceptance. Observation and book processes never receive answer files."""

import argparse
import csv
import gzip
import json
import math
import subprocess
from collections import Counter
from pathlib import Path

from assessment import ROOT, check_meta, prior_walls, read, references, saved
from blind import digest
from discards import align, score_discards
from lesson import compare
from recovery_report import checked, require
from replay_blind import STUDY, VERSIONS, verify_batch
from round_metrics import bag, checkpoints, score_state, show, side
from turn_memory import TurnMemory

HOME = Path(__file__).resolve().parent
HISTORY = ROOT / "brain/evidence/vision-verify"


def decisions(actions, viewer, fps):
    turns = []
    for i, a in enumerate(actions):
        if a["action"] != "PLAY" or a["seat"] != viewer:
            continue
        f = math.ceil(a["time"] * fps) - 1
        prev = actions[i - 1] if i else None
        anchor = min(f, math.floor((prev["end"] + 0.6) * fps)) if prev else None
        if (
            not prev
            or prev["seat"] != viewer
            or prev["action"] not in ("DRAW", "PENG", "CHI")
            or anchor / fps < prev["end"]
        ):
            anchor = None
        turns.append(dict(frame=f, anchor=anchor, code=a["code"], time=a["end"]))
    require(len({t["frame"] for t in turns}) == len(turns), "同一帧对应多次本人出牌")
    return turns


def match_plays(turns, plays):
    pairs = align(
        [dict(t, seat=0) for t in turns],
        [dict(seat=0, code=p["code"], t_ms=p["ms"]) for p in plays],
    )
    return {
        turns[i]["frame"]: j
        for j, i in pairs.items()
        if turns[i]["code"] == plays[j]["code"]
    }


def public(view):
    values = Counter(("river", s, c) for s, r in enumerate(view["rivers"]) for c in r)
    values.update(
        ("meld", s, c) for s, m in enumerate(view["melds"]) for g in m for c in g
    )
    return values


def hand(tiles):
    return Counter({k: v for k, v in tiles.items() if k[0] == "hand"})


def compact(row):
    return dict(
        frame=row["frame"],
        t_ms=row["t_ms"],
        segment=row["segment"],
        reset=row["reset"],
        duplicate=row.get("duplicate", False),
        tiles=[
            t
            for t in row["tiles"]
            if t.get("seat_pending") or t["zone"] == "river" and t["code"]
        ],
        changes=[e for e in row["changes"] if e["kind"] == "discard"],
        memory=row["memory"],
    )


def observe(source, direct=None):
    turns = TurnMemory()
    signals = []
    emitted = []
    states = {v: [] for v in VERSIONS}
    over = Counter()
    for n, line in enumerate(source):
        raw = json.loads(line)
        current = turns.step(raw)
        if direct is not None:
            require(
                current == json.loads(next(direct)),
                f"V18 直接预测与 V17 观测回放不同 #{n}",
            )
        require(raw["frame"] == n and raw["t_ms"] == 200 * n, "观测时间不连续")
        for v, r in zip(VERSIONS, (raw, current)):
            items = r["memory"]["items"]
            require(
                len({t["id"] for t in items}) == len(items)
                and all(t["frame"] <= n and t["ms"] <= r["t_ms"] for t in items),
                "重复编号或使用后续证据",
            )
            states[v].append(bag(items))
            over[v] += r["memory"]["conflict"]
        old = compact(raw)
        for e in old["changes"]:
            require(e["reported_ms"] == raw["t_ms"], "报出时间与帧不符")
            emitted.append(dict(e, segment=raw["segment"], t_ms=raw["t_ms"]))
        signals.append(
            json.dumps(
                dict(previous=old, current=dict(old, memory=current["memory"])),
                separators=(",", ":"),
            )
        )
    if direct is not None:
        require(not next(direct, None), "V18 预测帧多于 V17")
    lines = subprocess.check_output(
        ["node", HOME / "replay_stream.cjs"], input="\n".join(signals), text=True
    ).splitlines()
    plays = json.loads(lines.pop())
    require(len(lines) == len(signals), "牌谱帧数不符")
    return states, over, emitted, [json.loads(line) for line in lines], plays


def assess_lesson(p, turn, truth, missing):
    d = p["candidates"][missing]
    result = dict(
        reported=p["frame"],
        basis=p["basis"],
        source=d.get("frame"),
        blocked=d["blocked"],
    )
    if not d.get("view"):
        return result
    view = d["view"]
    try:
        response = compare(view)
    except ValueError as exc:
        return dict(result, blocked=str(exc))
    # Ground truth is used only after producing all legal choices.
    cards = set(view["hand"])
    forced = {t for t in cards if t[0] == missing}
    choices = {c["code"]: c for c in response["choices"]}
    require(
        set(choices) == (forced or cards)
        and len(choices) == len(response["choices"])
        and response["best"] in choices,
        "不合法候选",
    )
    if p["code"] not in choices:
        return dict(result, blocked="实际弃牌不合法")
    seen = public(view)
    seen.update(("hand", 0, c) for c in view["hand"])
    best = choices[response["best"]]
    played = choices[p["code"]]
    return dict(
        result,
        actual_distance=played["distance"],
        actual_unseen=sum(played["draws"].values()),
        best_distance=best["distance"],
        best_unseen=sum(best["draws"].values()),
        best=response["best"],
        options=len(choices),
        wrong=int(not turn or d["frame"] > turn["frame"] or seen != truth),
    )


def score_game(root, group, clip, history, regression=None):
    job = root / group / clip
    src = root / "sealed" / ("current" if history else "v17") / clip
    if history or regression:
        receipt = checked(job / "video.mp4", src, "v17")
        if regression:
            require(
                receipt["input"] == regression["input"]
                and receipt["output"] == regression["v17"],
                "开发回放与原观测不符",
            )
    with gzip.open(src / "tracks.jsonl.gz") as source:
        if history or regression:
            observations = observe(source)
        else:
            with gzip.open(root / "sealed/v18" / clip / "tracks.jsonl.gz") as direct:
                observations = observe(source, direct)
    return score_observed(job, group, history, observations)


def score_observed(job, group, history, observations, versions=VERSIONS):
    """Only open answers after the stream and all decision branches are final."""
    clip = job.name
    states, over, emitted, records, plays = observations
    plan, spec, actions, wall, full = check_meta(job)
    cfg = plan["config"]
    viewer = cfg["seat"]
    rule = cfg["rule"]
    seed = cfg["seed"]
    n = len(records)
    require(
        full
        and spec["format"] == [1024, 576, 5]
        and n == spec["frames"]
        and plan["record"]["version"] == rule + "-v1",
        "录像规格、规则或长度不符",
    )
    points = checkpoints(actions, 5, n)
    turns = decisions(actions, viewer, 5)
    if history:
        report = read(HISTORY / group / f"current-{rule}-{seed}.json")
        require(report["wall"] == wall and report["clip"] == clip, "历史录像不符")
        refs = [e["ref"] for e in report["discards"]["rows"] if "ref" in e]
        frame_path = job / "frames.jsonl.gz"
    else:
        refs = [
            dict(e, seat=side(e["seat"], viewer))
            for e in references(job)
            if e["time"] <= (n - 1) / 5 and (e["until"] <= n / 5 or e["seen"] >= 2)
        ]
        frame_path = job / "frames.jsonl"
    clear, _ = score_discards(refs, emitted)
    stats = {
        v: Counter(
            frames=n,
            conflicts=over[v],
            clear=clear["visible"],
            right=clear["visible_correct"],
            reports=len(emitted),
        )
        for v in versions
    }
    expected = {}
    wanted = set(points) | {t[k] for t in turns for k in ("frame", "anchor")}
    with gzip.open(frame_path) if history else frame_path.open() as frames:
        for i, (line, record) in enumerate(zip(frames, records, strict=True)):
            if i not in wanted:
                continue
            frame = json.loads(line)
            require(
                i == frame["frame"] == record["frame"]
                and abs(frame["t_ms"] - 200 * i) <= 1,
                "标注与预测错位",
            )
            expected[i] = bag(
                dict(t, seat=side(t["seat"], viewer)) for t in frame["tiles"]
            )
            if i in points:
                for v in versions:
                    stats[v].update(score_state(expected[i], states[v][i]))
    if history and "v17" in versions:
        require(
            all(
                stats["v17"][k] == report["state"]["counts"][k]
                for k in (
                    "exact",
                    "checkpoints",
                    "hand_exact",
                    "river_exact",
                    "meld_exact",
                )
            ),
            "历史分数不符",
        )
    missing = ""
    if rule == "sc":
        lack = next(a for a in actions if a["action"] == "LACK" and a["seat"] == viewer)
        require(all(lack["end"] <= t["frame"] / 5 for t in turns), "出牌前未定缺")
        missing = lack["code"]
    matches = match_plays(turns, plays)
    details = []
    for turn in turns:
        f, anchor = turn["frame"], turn["anchor"]
        truth = expected[f]
        detail = dict(
            seed=seed,
            rule=rule,
            group=group,
            frame=f,
            anchor=anchor,
            actual=turn["code"],
        )
        for v in versions:
            got = states[v][f]
            q = records[f][v]
            public_ok = public(q) == truth - hand(truth)
            anchored = (
                anchor is not None
                and expected[anchor] == truth
                and states[v][anchor] == truth
            )
            flags = dict(
                exact_pre=int(got == truth),
                lost=int(anchored and got != truth),
                record_ok=int(public_ok),
                hand_record=int(public_ok and hand(got) == hand(truth)),
                unpaused=int(not q["blocked"]),
                unsafe=int(not q["blocked"] and not public_ok),
                unpaused_correct=int(not q["blocked"] and public_ok),
                ready_record=int(
                    not q["blocked"] and public_ok and hand(got) == hand(truth)
                ),
            )
            stats[v].update(flags)
            stats[v]["plays"] += 1
            detail.update({v + "_" + k: value for k, value in flags.items()})
            detail[v + "_missing"] = show(truth - got)
            detail[v + "_excess"] = show(got - truth)
            detail[v + "_record_blocked"] = q["blocked"]
            detail[v + "_record_missing"] = show(truth - hand(truth) - public(q))
            detail[v + "_record_excess"] = show(public(q) - (truth - hand(truth)))
        if f in matches:
            lesson = assess_lesson(plays[matches[f]], turn, truth, missing)
        else:
            lesson = dict(blocked="未定位")
        details.append(dict(detail, **lesson))
    extras = [
        dict(code=p["code"], **assess_lesson(p, None, None, missing))
        for j, p in enumerate(plays)
        if j not in matches.values()
    ]
    stats[versions[-1]].update(
        located=len(matches),
        unmatched=len(extras),
        comparisons=sum("best" in d for d in details + extras),
        wrong=sum(d.get("wrong", 0) for d in details + extras),
    )
    return dict(
        group=group,
        seed=seed,
        rule=rule,
        viewer=viewer,
        wall=wall,
        clip=clip,
        stats=stats,
        turns=details,
        extras=extras,
    )


def previous_walls():
    previous = prior_walls()
    previous.update(read(STUDY.sources / "pilot-walls.json"))
    for key in (
        "retrain",
        "actions",
        "claims",
        "identity",
        "settling",
        "packs",
        "moves",
        "rivers",
        "reconcile",
        "reconcile/recheck",
        "reconcile/final",
        "recovery",
        "verify",
    ):
        p = ROOT / ("brain/evidence/vision-" + key) / "splits.json"
        manifest = read(p)
        previous.update(manifest.get("new_games", []))
        previous.update(manifest.get("new_stills", []))
    for area in ("changsha", "sichuan"):
        previous.add(
            read(ROOT / f"brain/evidence/vision-evaluation/{area}.json")["wall"]
        )
    require(len(previous) == STUDY.earlier_walls, "历史分组缺失")
    return previous


def summarize(games):
    summary = {}
    for rule in ("cs", "sc", "all"):
        summary[rule] = {}
        for version in VERSIONS:
            counts = Counter()
            for g in games:
                if rule == "all" or g["rule"] == rule:
                    counts.update(g["stats"][version])
            summary[rule][version] = counts
    return summary


def run(root, out, history=False, regression=False):
    if history:
        batches = read(HISTORY / "prediction-pairs.json")
    elif regression:
        batches = {"rounds": read(STUDY.sources / "blind/predictions.json")["pairs"]}
    else:
        for line in (STUDY.sources / "scoring.sha256").read_text().splitlines():
            require(digest(ROOT / line[66:]) == line[:64], "计分代码不符 " + line[66:])
        pairs = verify_batch(root)
        require(read(root / "sealed-predictions.json") == pairs, "配对记录已变化")
        batches = {"rounds": pairs}
    games = []
    for group, rows in batches.items():
        for r in rows:
            game = score_game(
                root, group, r["clip"], history, r if regression else None
            )
            games.append(game)
    walls = {g["wall"] for g in games}
    require(len(walls) == len(games) == (24 if history else 8), "牌墙重复或数量错误")
    if not history:
        prior = previous_walls()
        selected = read(STUDY.sources / "selection.json")
        if not regression:
            prior.update(selected)
            require(len(prior) == STUDY.earlier_walls + 8, "首轮独立牌墙清单不符")
            selected = read(STUDY.sources / "safety-selection.json")
        require(not walls & prior, "新盘与历史牌墙重合")
        require(
            all(
                g["wall"] == selected[2 * g["viewer"] + (g["rule"] == "sc")]
                for g in games
            ),
            "新盘顺序或牌墙与选样不符",
        )
        require(len({(g["viewer"], g["rule"]) for g in games}) == 8, "机位分组不完整")
    groups = {"regular": summarize([g for g in games if g["group"] != "stress"])}
    if history:
        groups["stress"] = summarize([g for g in games if g["group"] == "stress"])
    for sample in groups.values():
        for area in sample.values():
            stats = area["v18"]
            area["targets"] = {
                k: stats[y] > 0 and stats[x] * 100 >= limit * stats[y]
                for k, x, y, limit in (
                    ("position", "exact", "checkpoints", 80),
                    ("river", "river_exact", "river_points", 93),
                    ("hand", "hand_exact", "hand_points", 75),
                    ("meld", "meld_exact", "meld_points", 70),
                    ("clear", "right", "clear", 95),
                    ("pre", "exact_pre", "plays", 85),
                    ("record", "hand_record", "plays", 70),
                )
            }
            area["targets"].update(
                no_conflicts=not stats["conflicts"],
                safe_record=bool(stats["unpaused"]) and not stats["unsafe"],
                valid_inputs=bool(stats["comparisons"]) and not stats["wrong"],
            )
    out.mkdir(parents=True, exist_ok=False)
    saved(out / "results.json", groups)
    saved(out / "games.json", games)
    if history or regression:
        saved(
            out / "evaluation.json",
            dict(
                development=True,
                source="V18" if regression else "V17",
                basis="V17 observation replay",
            ),
        )
    else:
        saved(
            out / "predictions.json", dict(previous=len(prior), overlap=[], pairs=pairs)
        )
    details = [d for g in games for d in g["turns"]]
    with (out / "plays.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(
            fp, fieldnames=list(dict.fromkeys(k for row in details for k in row))
        )
        writer.writeheader()
        writer.writerows(details)
    for group, summary in groups.items():
        print(group, dict(summary["all"]["v18"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--history", action="store_true")
    mode.add_argument(
        "--regression", action="store_true", help="仅作 V18 已开分八盘的开发回归"
    )
    run(**vars(parser.parse_args()))
