"""Build a local, self-contained index of scored decisions. Videos stay in the studio."""

import json
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EVIDENCE = ROOT / "brain/evidence/vision-replay"
OUTPUT = ROOT / "outputs/vision-replay/index.html"


def cohort(folder, label, version, videos, stress=False):
    games = json.loads((EVIDENCE / folder / "games.json").read_text())
    rows, extras = [], []
    for game in sorted(games, key=lambda g: g["seed"]):
        if (game["group"] == "stress") != stress:
            continue
        if game["group"] not in ("rounds", "repeat", "stress") or not re.fullmatch(
            "[0-9a-f]{16}", game["clip"]
        ):
            raise ValueError("录像分组或编号异常")
        video = ROOT / "build" / videos / game["group"] / game["clip"] / "video.mp4"
        local = os.path.relpath(video, OUTPUT.parent) if video.is_file() else None
        rows.extend(dict(row, video=local) for row in game["turns"])
        for extra in game["extras"]:
            extras.append(
                dict(extra, seed=game["seed"], rule=game["rule"], video=local)
            )
    if not rows:
        raise ValueError("没有已开分的本人弃牌")
    return {"label": label, "version": version, "rows": rows, "extras": extras}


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
    template = (HERE / "review/decisions.html").read_text()
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    OUTPUT.parent.mkdir(exist_ok=True, parents=True)
    OUTPUT.write_text(template.replace("<!-- decisions -->", payload))
    print(OUTPUT)


if __name__ == "__main__":
    build()
