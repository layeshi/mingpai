"""V08 studio fixtures, selected before reading any recognition outputs."""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import count, islice
from pathlib import Path

from dataset import ROOT, split, wall_id

sys.path.insert(0, str(ROOT / "brain/virtual"))
import generate
from plan import build_legacy as build, wall

CONFIG = {
    "cs": (170801, 3, "jade", "club", "warm"),
    "sc": (172801, 1, "ocean", "home", "day"),
}


def choose(rule):
    start, seat, style, room, light = CONFIG[rule]

    def candidate(seed):
        plan = build(
            {
                "rule": rule,
                "seat": seat,
                "style": style,
                "room": room,
                "light": light,
                "seed": seed,
                "motion": seed + 1,
                "camera": seed + 2,
                "visual": seed + 3,
                "layout": "natural",
            }
        )
        acts = [a["action"] for a in plan["events"]]
        if (
            acts.count("PLAY") >= 8
            and set(acts) & {"GANG", "CHI", "PENG"}
            and sum(a in ("HU", "SELF") for a in acts) >= (1 if rule == "cs" else 2)
            and (rule != "cs" or "BIRD" in acts)
        ):
            return plan
        return None

    seeds = islice((s for s in count(start) if split(wall_id(wall(s))) == "test"), 128)
    with ThreadPoolExecutor(max_workers=4) as pool:
        return min(
            filter(None, pool.map(candidate, seeds)),
            key=lambda p: (p["duration"], p["config"]["seed"]),
        )


def main(folder, rule):
    generate.JOBS = folder.resolve()
    generate.JOBS.mkdir(parents=True, exist_ok=True)
    generate.FORMATS["evaluation"] = [1024, 576, 5]
    plan = choose(rule)
    print(plan["config"], plan["duration"], wall_id(plan["record"]["wall"]), flush=True)
    job = next(
        (
            p.parent
            for p in generate.JOBS.glob("*/plan.json")
            if generate.read(p) == plan
        ),
        None,
    )
    if job is None:
        job = generate.create(plan, generate.window(plan, "evaluation", 0, 0))
    generate.render(job)
    if generate.read(job / "status.json")["state"] != "done":
        raise RuntimeError("请查看渲染进度后续做")
    print("done", job)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("rule", choices=CONFIG)
    main(**vars(p.parse_args()))
