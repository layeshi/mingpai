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
                        if f in row.get("v182_links", [])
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
    if parser.parse_args().v182:
        turn_reports()
    else:
        build()
