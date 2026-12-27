"""Eight independent V14 rounds with balanced viewpoints and action coverage."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import count, islice
from pathlib import Path

from action_rounds import build, generate, split, wall, wall_id


def choose(index, start=420000, scenario=None):
    seat, variant = divmod(index, 2)
    rule = ("cs", "sc")[variant]
    ocean = (seat % 2) ^ variant
    daylight = (seat in (1, 2)) ^ bool(variant)

    def candidate(seed):
        plan = build(
            {
                "rule": rule,
                "seat": seat,
                "style": "ocean" if ocean else "jade",
                "room": "home" if ocean else "club",
                "light": "day" if daylight else "warm",
                "seed": seed,
                "motion": seed + 1,
                "camera": seed + 2,
                "visual": seed + 3,
                "layout": "natural",
            }
        )
        if scenario is not None:
            return scenario(index, plan)
        own = [
            e["end"]
            for e in plan["events"]
            if e["action"] == "PLAY" and e["seat"] == seat
        ]
        if len(own) < 2 or plan["duration"] - min(own) < 35:
            return None
        acts = [e["action"] for e in plan["events"]]
        if (
            acts.count("PLAY") >= 8
            and "PENG" in acts
            and acts.count("CHI") + acts.count("PENG") >= (3 if index in (3, 6) else 2)
            and ("HU" in acts or "SELF" in acts)
            and (index != 0 or "CHI" in acts)
            and (index != 5 or "UPGRADE" in acts)
            and (
                index not in (0, 1, 4, 7)
                or any(
                    e["action"] in ("PENG", "CHI") and e["seat"] == seat
                    for e in plan["events"]
                )
            )
        ):
            return plan
        return None

    seeds = (
        s for s in count(start + 10000 * index) if split(wall_id(wall(s))) == "test"
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        while True:
            plans = list(filter(None, pool.map(candidate, islice(seeds, 192))))
            if plans:
                return min(plans, key=lambda p: (p["duration"], p["config"]["seed"]))


def main(folder, indices, selector=choose):
    generate.JOBS = folder.resolve()
    generate.JOBS.mkdir(parents=True, exist_ok=True)
    generate.FORMATS["evaluation"] = [1024, 576, 5]

    def job_for(index):
        plan = selector(index)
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
        print(
            index,
            job.name,
            plan["config"],
            plan["duration"],
            wall_id(plan["record"]["wall"]),
            flush=True,
        )
        return job

    with ThreadPoolExecutor(max_workers=1) as pool:
        for job in pool.map(job_for, indices):
            generate.render(job)
            if generate.read(job / "status.json")["state"] != "done":
                raise RuntimeError(f"请检查渲染进度 {job}")
            print("done", job, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument(
        "--indices", type=int, nargs="+", choices=range(8), default=range(8)
    )
    main(**vars(cli.parse_args()))
