"""Paired synthetic camera trials. Exact same game, wall, and physical trajectories."""

import argparse
from copy import deepcopy
from pathlib import Path

import generate
from plan import ROOT, build_legacy

PROFILES = {
    "reading": ("ink", "day", 52, 2, 0.0),
    "turn": ("ivory", "glare", 18, 42, 0.0),
    "occlusion": ("ink", "warm", 46, -9, 0.22),
    "wide": ("ivory", "day", 47, 4, 0.0),
    "ink_only": ("ink", None, None, None, 0.0),
    "ivory_only": ("ivory", None, None, None, 0.0),
    "hold_only": (None, None, None, None, 0.22),
    "turn_only": (None, None, 18, 42, 0.0),
    "reading_only": (None, None, 52, 2, 0.0),
    "glare_only": (None, "glare", None, None, 0.0),
    "wide_only": (None, None, None, None, 0.0),
}


def variant(source, profile):
    if profile == "reference":
        return deepcopy(source)
    if profile not in PROFILES:
        raise ValueError("未知 V19 拍摄方案")
    plan = deepcopy(source)
    skin, light, pitch, yaw, delay = PROFILES[profile]
    cfg = plan["config"]
    if light:
        cfg["light"] = light
    if skin:
        cfg["v19_style"] = skin
    cfg["v19_profile"] = "wide" if profile == "wide_only" else profile
    if profile == "wide_only":
        cfg["v19_condition"] = profile
    glances = plan.setdefault("glances", [])
    for event in plan["events"]:
        if event["seat"] != cfg["seat"] or event["action"] != "DRAW":
            continue
        a, b = event["time"], event["end"]
        if pitch is not None:
            glances.append([round(a - 0.32, 5), round(b + 1.1, 5), pitch, yaw])
        if delay:
            for hold in plan["holds"]:
                if hold[2] in event["tiles"] and a - 0.4 <= hold[3] <= b:
                    # Only delay the hand releasing the newly placed tile.
                    # Do not move the tile or overlap the next grip of that hand.
                    next_grip = min(
                        [
                            h[3]
                            for h in plan["holds"]
                            if h[:2] == hold[:2] and h[3] > hold[4]
                        ]
                        + [plan["duration"]]
                    )
                    hold[4] = round(
                        max(hold[4], min(hold[4] + delay, next_grip - 0.12)), 5
                    )
    return plan


def create(plan, profile, fps, start, length):
    if fps not in (5, 15, 30):
        raise ValueError("帧率须为 5、15 或 30")
    plan = variant(plan, profile)
    skin = plan["config"].get("v19_style")
    if skin and not all(
        (ROOT / "build/v19" / skin / f"{s}{n}.png").is_file()
        for s in "WBT"
        for n in range(1, 10)
    ):
        raise ValueError("请先生成 V19 字模")
    generate.FORMATS["v19"] = [1024, 576, fps]
    generate.JOBS.mkdir(exist_ok=True, parents=True)
    return generate.create(plan, generate.window(plan, "v19", start, length))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--plan", type=Path)
    cli.add_argument("--seed", type=int, default=3410000)
    cli.add_argument("--seat", type=int, choices=range(4), default=0)
    cli.add_argument("--rule", choices=["sc", "cs"], default="cs")
    cli.add_argument("--profile", choices=["reference", *PROFILES], default="reading")
    cli.add_argument("--fps", type=int, default=15)
    cli.add_argument("--start", type=float, default=0.0)
    cli.add_argument("--length", type=float, default=0.0)
    cli.add_argument("--render", action="store_true")
    args = cli.parse_args()
    n = args.seed
    source = (
        generate.read(args.plan)
        if args.plan
        else build_legacy(
            {
                "seed": n,
                "motion": n + 1,
                "camera": n + 2,
                "visual": n + 3,
                "rule": args.rule,
                "seat": args.seat,
            }
        )
    )
    generate.JOBS = args.folder.resolve()
    job = create(source, args.profile, args.fps, args.start, args.length)
    print(job, flush=True)
    if args.render:
        generate.render(job)


if __name__ == "__main__":
    main()
