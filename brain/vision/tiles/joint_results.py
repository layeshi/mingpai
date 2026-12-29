"""Make the scored turns readable without opening the local raw observations."""

import csv
import gzip
import json
from pathlib import Path

E = Path(__file__).resolve().parents[2] / "evidence/vision-joint"
TITLES = {
    "baseline": "V18.3",
    "resume": "V18.4",
    "v19": "仅换视觉",
    "joint": "V19 试用组合",
}


def export():
    with gzip.open(E / "blind-games.json.gz") as src:
        games = json.load(src)
    with (E / "blind-turns.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        row = ["分组", "盘号", "玩法", "座位", "已离场家数", "出牌前帧", "实际弃牌"]
        for name in TITLES.values():
            row.extend(
                name + suffix
                for suffix in [
                    "候选帧",
                    "报出帧",
                    "合格",
                    "候选核对",
                    "暂停原因",
                    "公开牌漏暂停",
                    "错误或过晚",
                ]
            )
        writer.writerow([*row, "相对基线"])
        for game in games:
            batch = {"rounds": "常规一", "repeat": "常规二", "stress": "专项"}[
                game["batch"]
            ]
            for t in game["turns"]:
                row = [
                    batch,
                    game["seed"],
                    game["rule"] + "-v1",
                    game["viewer"],
                    t["after_win"],
                    t["frame"],
                    t["actual"],
                ]
                for v in TITLES:
                    d = t[v]
                    row.extend(
                        [
                            d["source"],
                            d["reported"],
                            int(d["ok"]),
                            d["status"],
                            d["blocked"],
                            int(d["unsafe"]),
                            int(d["wrong"]),
                        ]
                    )
                writer.writerow(
                    [*row, int(t["joint"]["ok"]) - int(t["baseline"]["ok"])]
                )


if __name__ == "__main__":
    export()
