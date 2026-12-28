"""Build a local, self-contained index of scored decisions. Videos stay in the studio."""

import argparse
import json
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EVIDENCE = ROOT / "brain/evidence/vision-replay"
OUTPUT = ROOT / "outputs/vision-replay/index.html"


def cohort(
    folder, label, version, videos, stress=False, *, evidence=EVIDENCE, output=OUTPUT
):
    games = json.loads((evidence / folder / "games.json").read_text())
    rows, extras = [], []
    for game in sorted(games, key=lambda g: g["seed"]):
        if (game["group"] == "stress") != stress:
            continue
        if game["group"] not in ("rounds", "repeat", "stress") or not re.fullmatch(
            "[0-9a-f]{16}", game["clip"]
        ):
            raise ValueError("录像分组或编号异常")
        video = ROOT / "build" / videos / game["group"] / game["clip"] / "video.mp4"
        local = os.path.relpath(video, output.parent) if video.is_file() else None
        sources = {
            (link["actionFrame"], link["frame"]) for link in game.get("links", [])
        }
        for row in game["turns"]:
            rows.append(
                dict(
                    row,
                    video=local,
                    transfers=[
                        [start, f]
                        for start, f in sorted(sources)
                        if f
                        in row.get(
                            "v183_links" if version == "V18.3" else "v182_links", []
                        )
                    ],
                )
            )
        for extra in game["extras"]:
            extras.append(
                dict(extra, seed=game["seed"], rule=game["rule"], video=local)
            )
    if not rows:
        raise ValueError("没有已开分的本人弃牌")
    return {"label": label, "version": version, "rows": rows, "extras": extras}


def turn_reports():
    evidence = EVIDENCE.parent / "vision-turn-order"
    output = OUTPUT.parent.parent / "vision-turn-order/index.html"
    data = {}
    for key, label, batch, videos, stress in (
        ("check", "修订独立常规", "revision/new", "v182/revision", False),
        ("special", "修订独立专项", "revision/new", "v182/revision", True),
        ("new", "首轮新盘常规", "new", "v182/validation", False),
        ("targeted", "首轮新盘专项", "new", "v182/validation", True),
        ("fixed", "首轮常规修订回归", "revision/first", "v182/validation", False),
        ("challenge", "首轮专项修订回归", "revision/first", "v182/validation", True),
        ("independent", "原独立八盘回归", "revision/independent", "v18-safety", False),
        ("first", "首测八盘回归", "revision/known", "v18", False),
        ("regular", "历史常规", "revision/history", "v17", False),
        ("stress", "历史专项", "revision/history", "v17", True),
    ):
        if (evidence / batch / "games.json").is_file():
            data[key] = cohort(
                batch,
                "V18.2 · " + label,
                "V18.2",
                videos,
                stress,
                evidence=evidence,
                output=output,
            )
    if not data:
        raise ValueError("还没有 V18.2 的评测记录")
    write(data, output)


def continuity_reports():
    evidence = EVIDENCE.parent / "vision-continuity"
    output = OUTPUT.parent.parent / "vision-continuity/index.html"
    data = {}
    for batch, label, videos in (
        ("revision/holdout", "修订独立", "v183/revision"),
        ("revision/validation", "首轮新盘修订回归", "v183/validation"),
        ("validation", "首轮独立", "v183/validation"),
        ("new", "V18.2 修订组回归", "v182/revision"),
        ("first", "V18.2 首轮回归", "v182/validation"),
        ("independent", "V18.1 原独立组回归", "v18-safety"),
        ("known", "V18 首测回归", "v18"),
        ("history", "V17 历史回归", "v17"),
        ("archive", "V16 安全修订回归", "v16"),
    ):
        if not (evidence / batch / "games.json").is_file():
            continue
        for stress in (False, True):
            if stress and batch in ("independent", "known"):
                continue
            suffix = "专项" if stress else "常规"
            group = cohort(
                batch,
                "V18.3 · " + label + suffix,
                "V18.3",
                videos,
                stress,
                evidence=evidence,
                output=output,
            )
            if batch == "archive":
                safety = json.loads(
                    (evidence / "safety/results/archive.json").read_text()
                )
                apply_safety_checks(group, safety, stress)
            data[batch + ("-stress" if stress else "")] = group
    if not data:
        raise ValueError("还没有 V18.3 的评测记录")
    write(data, output)


def apply_safety_checks(group, safety, stress):
    """Keep the pre-fix audit cause alongside each verified replacement."""
    by_turn = {(r["seed"], r["frame"]): r for r in group["rows"]}
    for change in safety["changes"]:
        old, new = change["old"], change["new"]
        if (old["group"] == "stress") != stress:
            continue
        key = (change["seed"], change["frame"])
        row = by_turn[key]
        if {k: row[k] for k in old} != old or (new["seed"], new["frame"]) != key:
            raise ValueError("安全修订与原始弃牌不符")
        if old["v183_unsafe"]:
            reason = "公开牌错误且未暂停"
        elif old.get("wrong"):
            reason = "采用帧过晚" if old["source"] > old["frame"] else "比较手牌有误"
        else:
            raise ValueError("安全修订没有对应的原始错误")
        by_turn[key] = dict(
            new, video=row["video"], transfers=row["transfers"], safety=reason
        )
    group["rows"] = list(by_turn.values())


def build():
    data = {}
    if (EVIDENCE / "revision/independent/results.json").is_file():
        data["independent"] = cohort(
            "revision/independent", "V18.1 · 独立检查", "V18.1", "v18-safety"
        )
    data["first"] = cohort("blind", "V18 · 首轮盲测", "V18", "v18")
    data["known"] = cohort("revision/known", "V18.1 · 首轮八盘回归", "V18.1", "v18")
    data["regular"] = cohort("history", "V18 · 历史常规", "V18", "v17")
    data["stress"] = cohort("history", "V18 · 历史专项", "V18", "v17", True)
    data["fixed"] = cohort("revision/history", "V18.1 · 历史常规", "V18.1", "v17")
    data["challenge"] = cohort(
        "revision/history", "V18.1 · 历史专项", "V18.1", "v17", True
    )
    write(data, OUTPUT)


def write(data, output):
    template = (HERE / "review/decisions.html").read_text()
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(template.replace("<!-- decisions -->", payload))
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v182", action="store_true")
    parser.add_argument("--v183", action="store_true")
    args = parser.parse_args()
    if args.v183:
        continuity_reports()
    elif args.v182:
        turn_reports()
    else:
        build()
