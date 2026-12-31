"""Two held-out, end-to-end games. Choose only by rule coverage and rendering cost."""

import argparse
import sys
from pathlib import Path

from dataset import ROOT, split, wall_id

sys.path.insert(0, str(ROOT / "brain/virtual"))
import generate
from plan import build_legacy as build, wall


def select():
    for rule, start, limit, seat in [("cs", 88700, 138, 1), ("sc", 89700, 180, 3)]:
        for seed in range(start, start + 1500):
            if split(wall_id(wall(seed))) != "test":
                continue
            cfg = {
                "rule": rule,
                "seat": seat,
                "seed": seed,
                "motion": seed + 1,
                "camera": seed + 2,
                "visual": seed + 3,
                "room": "home" if rule == "cs" else "club",
                "style": "jade" if rule == "cs" else "ocean",
                "light": "day" if rule == "cs" else "warm",
                "layout": "natural",
            }
            plan = build(cfg)
            actions = [e["action"] for e in plan["events"]]
            if (
                plan["duration"] <= limit
                and actions.count("PLAY") >= 8
                and set(actions) & {"PENG", "CHI", "GANG"}
                and sum(t in ("HU", "SELF") for t in actions)
                >= (1 if rule == "cs" else 2)
            ):
                yield plan
                break
        else:
            raise ValueError("No round satisfies the predeclared bounds")


def main(folder):
    generate.JOBS = folder.resolve()
    generate.JOBS.mkdir(parents=True, exist_ok=True)
    generate.FORMATS["evaluation"] = [1024, 576, 5]
    jobs = []
    for plan in select():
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
        print(job.name, plan["config"], plan["duration"], flush=True)
        jobs.append(job)
    for job in jobs:
        generate.render(job)
        if generate.read(job / "status.json")["state"] != "done":
            raise RuntimeError("render paused")
        print("complete", job.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    main(**vars(p.parse_args()))
