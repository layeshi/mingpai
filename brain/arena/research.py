"""Read local development evidence. Never open sealed answers here."""

import gzip
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from hashlib import sha256

from engine import ROOT
from store import read


def diagnose(run, data):
    """Group by first divergent decision and observed outcome, without attributing causality."""
    groups = defaultdict(list)
    complete = {w["group"] for w in data["walls"]}
    for pair in data["pairs"]:
        if pair["group"] not in complete or pair["delta"] >= 0:
            continue
        k, step, seat = pair["pair"] * 2, pair["first"], pair["seat"]
        a, b = run.records[k], run.records[k + 1]
        if step is None or step >= min(len(a["actions"]), len(b["actions"])):
            continue
        moves = [r["actions"][step] for r in (a, b)]
        category = (
            "弃牌"
            if all(x.startswith("PLAY ") for x in moves)
            else "杠牌"
            if any("GANG" in x for x in moves)
            else "吃碰与过牌"
        )
        outcome = (
            "甲放铳"
            if a["payer"] == seat
            else "仅乙和牌"
            if b["winner"] == seat and a["winner"] != seat
            else "结算差异"
        )
        groups[category + " · " + outcome].append(
            dict(pair=pair["pair"], moves=moves, delta=pair["delta"], step=step)
        )
    return [
        dict(label=k, total=sum(x["delta"] for x in g), cases=sorted(g, key=lambda x: x["delta"]))
        for k, g in sorted(groups.items())
    ]


def probe(run, pair):
    if type(pair) != int or pair < 0 or pair * 2 + 1 >= len(run.jobs):
        raise ValueError("无此配对")
    info = run.details()
    if info["state"] != "complete":
        raise ValueError("须先通过完整性检查")
    p = info["pairs"][pair]
    step = p["first"]
    if step is None:
        raise ValueError("双方没有分歧")
    seat = p["seat"]
    move = run.game(pair * 2 + 1)["frames"][step]["players"][seat]["action"]
    game = run.branch(pair * 2, step, move)
    if any(v["us"] > run.cfg["limit"] * 1000 for f in game["frames"] for v in f["players"]):
        raise ValueError("试走超时")
    return dict(
        action=move,
        score=game["scores"][seat],
        original=p["scores"][0],
        payer=game["payer"] == seat,
        win=game["winner"] == seat,
    )


def catalog():
    folder = ROOT / "evidence"
    trials = []
    for path, title in [("strength/standard", "第一轮"), ("round2/paired", "第二轮")]:
        source = folder / path
        plan = read(source / "plan.json")
        report = read(source / "summary.json")
        for rule, first in plan["starts"].items():
            with gzip.open(source / (rule + ".tsv.gz")) as stream:
                rows = [list(map(int, line.split())) for line in stream]
            if (
                [r[:2] for r in rows]
                != [[s, i] for s in range(first, first + plan["count"]) for i in range(4)]
                or any(len(r) != 9 or r[8] >= 500000 for r in rows)
                or sum(r[3] - r[2] for r in rows) / len(rows) != report[rule]["mean"]
            ):
                raise ValueError("对战记录不完整")
            worst = min(rows, key=lambda r: r[3] - r[2])
            trials.append(
                dict(
                    title=title,
                    rule=rule,
                    first=first,
                    binary=plan["binary"],
                    worst=worst,
                    **report[rule],
                )
            )
    budgets = []
    for p in sorted((ROOT.parent / "build").glob("*/ledger.json")):
        ledger = read(p)
        if {"used", "seconds", "history"} <= ledger.keys():
            budgets.append(
                dict(
                    name=p.parent.name,
                    used=ledger["used"],
                    limit=ledger["seconds"],
                    status="未结算"
                    if "started" in ledger
                    else (ledger["history"] or ["未开始"])[-1],
                )
            )
    device = read(folder / "round2/benchmark.json")["groups"]
    bank = ROOT / "fixtures/bank/summary.json"
    return dict(
        trials=trials,
        budgets=budgets,
        device=device,
        train=read(folder / "p4-p7/synthetic.json"),
        bank=read(bank) if bank.exists() else {},
    )


def sample(category, index):
    root = ROOT / "fixtures/bank"
    if category not in read(ROOT / "fixtures/corpus.json")["categories"] or not 0 <= index < 10000:
        raise ValueError("题号无效")
    key = f"development/{category}.jsonl.gz"
    path = root / key
    if sha256(path.read_bytes()).hexdigest() != read(root / "summary.json")["files"][key]:
        raise ValueError("开发题库已改变，请重新核对")
    with gzip.open(path, "rt") as f:
        for n, line in enumerate(f):
            if n == index:
                item = json.loads(line)
                if item["split"] != "development" or item["category"] != category:
                    raise ValueError("题目与分组不符")
                return item
    raise ValueError("没有更多开发题")


def analyze(binary, rows):
    # The core consumes discard counts. IDs below only identify entries in this
    # snapshot, they do not assert temporal order or reconstruct unseen moves.
    tiles = [s + str(i) for s in "wpb" for i in range(1, 10)] + list("ESWNRGH")
    if (
        not isinstance(rows, list)
        or len(rows) != 5
        or any(
            not isinstance(row, list) or len(row) > 16 or any(t not in tiles for t in row)
            for row in rows
        )
        or len(rows[-1]) not in (13, 14)
    ):
        raise ValueError("需要四行公开牌和一行完整手牌")
    phase = "draw" if len(rows[-1]) == 13 else "discard"
    lines = [f"basic-v1 1 1 1 0 {phase} -", "hand " + " ".join(rows[-1])]
    for i, row in enumerate(rows[:4]):
        for t in row:
            lines.append(f"{len(lines) - 1} {i} out {t}")
    p = subprocess.run(
        [Path(binary).with_name("mingju_check")],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        timeout=3,
    )
    if p.returncode:
        raise ValueError("牌张冲突，请核对手牌和公开牌")

    def label(t):
        return (
            "东南西北中发白"["ESWNRGH".index(t)]
            if len(t) == 1
            else t[1] + "万筒条"["wpb".index(t[0])]
        )

    result = []
    for line in p.stdout.splitlines():
        fields = line.split()
        kind = fields.pop(0)
        if kind == "win":
            result.append("当前手牌可以和牌")
            continue
        title = (
            "待摸"
            if kind == "draw"
            else ("建议打" if kind == "best" else "也可打") + label(fields.pop(0))
        )
        d = dict(x.split("=") for x in fields)
        result.append(
            f"{title}　向听 {d.pop('shanten')}　进张未见 {d.pop('unseen')} 张\n"
            + "　".join(label(k) + "×" + v for k, v in d.items())
        )
    return {"text": "\n".join(result)}
