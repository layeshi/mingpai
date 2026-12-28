"""Lock the studio jobs separately, before running either desktop book."""

import argparse
from pathlib import Path

from assessment import ROOT, read, saved
from blind import digest
from recovery_report import require
from stay_rounds import choose, generate, wall_id
from turn_blind import STUDY, challenge, prior

GROUPS = {
    "rounds": (2320000, range(8)),
    "repeat": (2420000, range(8)),
    "stress": (2520000, (0, 1, 6)),
}


def special(slot, plan):
    if slot == 6:
        return challenge(slot, plan)
    viewer = plan["config"]["seat"]
    events = plan["events"]
    plays = [e for e in events if e["action"] == "PLAY"]
    own = [e for e in plays if e["seat"] == viewer]
    if len(own) < 2 or len(plays) < 8:
        return None
    for event in events:
        if event["seat"] != viewer or event["action"] != ("CHI", "PENG")[slot]:
            continue
        if slot == 0 and event["end"] < own[-1]["time"]:
            return plan
        if slot == 1 and event["end"] + 10 < own[-1]["time"]:
            start = event["end"] + 5
            plan["glances"] = [
                [start, start + 3, 15, 54],
                [start + 3, start + 5, 50, 0],
            ]
            return plan
    return None


def previous(revision=False):
    walls = prior() | {r["wall"] for r in read(STUDY.sources / "new/selection.json")}
    require(len(walls) == 247, "历史墙清单不完整")
    if revision:
        walls.update(
            r["wall"]
            for r in read(ROOT / "brain/evidence/vision-continuity/selection.json")
        )
        require(len(walls) == 266, "首轮墙清单不完整")
    return walls


def validate(rows, revision=False):
    require(
        [(r["group"], r["slot"]) for r in rows]
        == [(g, i) for g, (_, slots) in GROUPS.items() for i in slots],
        "样本槽位不完整",
    )
    walls = {r["wall"] for r in rows}
    require(len(walls) == len(rows) and not walls & previous(revision), "牌墙重合")
    require(len({r["clip"] for r in rows}) == len(rows), "匿名编号重复")


def select(root, revision=False):
    rows = []
    generate.FORMATS["evaluation"] = [1024, 576, 5]
    for group, (start, slots) in GROUPS.items():
        if revision:
            start += 300000
        generate.JOBS = (root / group).resolve()
        generate.JOBS.mkdir(parents=True, exist_ok=True)
        for i in slots:
            plan = choose(i, start, special if group == "stress" else None)
            spec = generate.window(plan, "evaluation", 0, 0)
            job = next(
                (
                    p.parent
                    for p in generate.JOBS.glob("*/plan.json")
                    if read(p) == plan
                ),
                None,
            )
            if not job:
                job = generate.create(plan, spec)
            require(read(job / "settings.json") == spec, "影片规格已改变")
            rows.append(
                {
                    "group": group,
                    "slot": i,
                    "clip": job.name,
                    "wall": wall_id(plan["record"]["wall"]),
                    "plan": digest(job / "plan.json"),
                }
            )
            print("selected", group, i, job.name, flush=True)
    validate(rows, revision)
    path = root / "selection.json"
    if path.exists():
        require(rows == read(path), "已锁定选样有变")
    else:
        saved(path, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--revision", action="store_true")
    select(**vars(p.parse_args()))
