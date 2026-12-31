"""Fresh V07 full games. Select by public action coverage and length before inference."""

import argparse
import sys
from pathlib import Path

from dataset import ROOT, split, wall_id

sys.path.insert(0, str(ROOT / "brain/virtual"))
import generate
from plan import build_legacy as build, wall

# Reverse the V06 style/rule pairing. Do not pick on detection results.
CONFIG = {
    "cs": (120700, 2, "ocean", "home", "day", 95),
    "sc": (122700, 0, "jade", "club", "warm", 115),
}


# Cached results of the deterministic search. --rescan repeats the original search.
SEEDS = {"cs": 121416, "sc": 128425}


def choose(rule, rescan=False):
    start, seat, style, room, light, limit = CONFIG[rule]
    for seed in range(start, start + 6000) if rescan else [SEEDS[rule]]:
        if split(wall_id(wall(seed))) != "test":
            continue
        plan = build(
            {
                "rule": rule,
                "seed": seed,
                "seat": seat,
                "motion": seed + 1,
                "camera": seed + 2,
                "visual": seed + 3,
                "room": room,
                "light": light,
                "style": style,
                "layout": "natural",
            }
        )
        actions = [a["action"] for a in plan["events"]]
        if (
            plan["duration"] <= limit
            and actions.count("PLAY") >= 8
            and set(actions) & {"CHI", "PENG", "GANG"}
            and sum(a in ("HU", "SELF") for a in actions) >= (1 if rule == "cs" else 2)
        ):
            if seed != SEEDS[rule]:
                raise ValueError("选局结果与备案不一致")
            return plan
    raise ValueError("没有满足条件的完整牌局")


def main(folder, rule, rescan):
    root = folder.resolve()
    generate.JOBS = root
    root.mkdir(parents=True, exist_ok=True)
    generate.FORMATS["evaluation"] = [1024, 576, 5]
    plan = choose(rule, rescan)
    print(
        rule,
        plan["config"],
        plan["duration"],
        wall_id(plan["record"]["wall"]),
        flush=True,
    )
    job = next(
        (p.parent for p in root.glob("*/plan.json") if generate.read(p) == plan), None
    )
    if job is None:
        job = generate.create(plan, generate.window(plan, "evaluation", 0, 0))
    generate.render(job)
    if generate.read(job / "status.json")["state"] != "done":
        raise RuntimeError("请检查渲染状态后续做")
    print("done", job)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("rule", choices=CONFIG)
    p.add_argument(
        "--rescan", action="store_true", help="重新搜索并核对第一副满足约定的测试墙"
    )
    main(**vars(p.parse_args()))
