"""Prepare held-out moving observations. Select by intended action, never by detection."""

import argparse
import sys
from pathlib import Path

from dataset import ROOT, split, wall_id

sys.path.insert(0, str(ROOT / "brain/virtual"))
import generate
from plan import build_legacy as build, wall


def batches(seeds=None):
    for i, seed in enumerate(seeds or [30417, 30419, 30430, 30433]):
        assert split(wall_id(wall(seed))) == "test"
        cfg = {
            "seed": seed,
            "rule": ["cs", "sc"][i % 2],
            "seat": i,
            "visual": seed + 10,
            "motion": seed + 20,
            "camera": seed + 30,
            "room": ["home", "club", "club", "home"][i],
            "light": ["day", "warm", "glare", "day"][i],
            "style": ["ocean", "jade", "jade", "ocean"][i],
            "layout": ["natural", "tidy", "crowded", "natural"][i],
        }
        plan = build(cfg)
        events = plan["events"]
        plays = [
            (j, e)
            for j, e in enumerate(events[:-2])
            if e["action"] == "PLAY"
            and e["time"] > 26
            and e["time"] < plan["duration"] - 10
        ]
        if not plays:
            raise ValueError("没有可用弃牌")

        # Prefer a claim, then a discard by the specified relative player.
        def rank(item, events=events, i=i, plan=plan):
            j, e = item
            return (
                events[j + 1]["action"] not in ("CHI", "PENG", "GANG", "OPEN", "BU"),
                (e["seat"] - i) % 4 != i,
                abs(e["time"] - plan["duration"] * 0.55),
            )

        _, e = min(plays, key=rank)
        yield plan, e["time"] - 1.45


def main(root, seeds=None):
    generate.JOBS = root.resolve()
    generate.JOBS.mkdir(parents=True, exist_ok=True)
    generate.FORMATS["tracking"] = [1024, 576, 10]
    for plan, start in batches(seeds):
        job = next(
            (
                j.parent
                for j in generate.JOBS.glob("*/plan.json")
                if generate.read(j) == plan
            ),
            None,
        )
        if not job:
            job = generate.create(plan, generate.window(plan, "tracking", start, 10))
        print(job.name, plan["config"], flush=True)
        generate.render(job)
        if generate.read(job / "status.json")["state"] != "done":
            raise RuntimeError("未完成")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
