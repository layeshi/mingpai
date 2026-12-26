"""V10 and V11 full rounds selected by action coverage, before inference."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import count, islice
from pathlib import Path

from action_rounds import build, generate, split, wall, wall_id

CONFIG = {
    "cs": (191001, 0, "jade", "club", "warm"),
    "sc": (195001, 3, "ocean", "home", "day"),
}


V11 = {
    "cs": (201101, 1, "ocean", "home", "day"),
    "sc": (205101, 2, "jade", "club", "warm"),
}


def choose(rule, config=CONFIG):
    start, seat, style, room, light = config[rule]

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
        acts = [e["action"] for e in plan["events"]]
        if (
            acts.count("PLAY") >= 8
            and "PENG" in acts
            and acts.count("CHI") + acts.count("PENG") >= 2
            and ("HU" in acts or "SELF" in acts)
        ):
            return plan
        return None

    seeds = (s for s in count(start) if split(wall_id(wall(s))) == "test")
    with ThreadPoolExecutor(max_workers=4) as pool:
        while True:
            plans = list(filter(None, pool.map(candidate, islice(seeds, 192))))
            if plans:
                return min(plans, key=lambda p: (p["duration"], p["config"]["seed"]))


def main(folder, rule, v11=False):
    generate.JOBS = folder.resolve()
    generate.JOBS.mkdir(parents=True, exist_ok=True)
    generate.FORMATS["evaluation"] = [1024, 576, 5]
    plan = choose(rule, V11 if v11 else CONFIG)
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
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("rule", choices=CONFIG)
    cli.add_argument("--v11", action="store_true")
    main(**vars(cli.parse_args()))
