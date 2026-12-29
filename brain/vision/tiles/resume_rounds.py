"""Generate an immutable list of new walls. No recognition or scoring in this process."""

import argparse
import time
from pathlib import Path

from assessment import ROOT, read, saved
from blind import digest
from continuity_rounds import previous
from recovery_report import require
from stay_rounds import choose, generate, wall_id
from turn_blind import challenge

GROUPS = (
    ("rounds", 2920000, tuple(range(8))),
    ("repeat", 3020000, tuple(range(8))),
    ("stress", 3120000, (0, 2, 5, 1)),
)


def reserve():
    prior = previous(True) | {
        r["wall"]
        for r in read(ROOT / "brain/evidence/vision-continuity/revision/selection.json")
    }
    require(len(prior) == 285, "历史样本数改变")
    return prior


def scenario(slot, p):
    if slot in (1, 5):
        return challenge(slot, p)
    s = p["config"]["seat"]
    plays = [e for e in p["events"] if e["action"] == "PLAY" and e["seat"] == s]
    if len(plays) < 2:
        return None
    for e in p["events"]:
        if e["action"] != "PENG" or e["seat"] == s or e["end"] + 6 >= plays[-1]["time"]:
            continue
        side = (e["seat"] - s) % 4
        if slot == 0:
            a = e["time"]
            p["glances"] = [[a - 0.3, a + 1.8, 19, 54 if side != 1 else -54]]
        else:
            a = e["time"] + 1
            p["glances"] = [
                [a, a + 2, 25, -55 if side == 1 else 55],
                [a + 2.1, a + 4.2, 42, 0],
            ]
        return p
    return None


def select(root):
    generate.FORMATS["evaluation"] = [1024, 576, 5]
    prior = reserve()
    rows = []
    require(not (root / "selection.json").exists(), "请使用原有选样或新目录")
    for group, start, slots in GROUPS:
        generate.JOBS = (root / group).resolve()
        generate.JOBS.mkdir(parents=True, exist_ok=True)
        for slot in slots:
            plan = choose(slot, start, scenario if group == "stress" else None)
            wall = wall_id(plan["record"]["wall"])
            require(wall not in prior, "历史牌墙重合")
            prior.add(wall)
            spec = generate.window(plan, "evaluation", 0, 0)
            job = generate.create(plan, spec)
            rows.append(
                {
                    "group": group,
                    "slot": slot,
                    "clip": job.name,
                    "wall": wall,
                    "plan": digest(job / "plan.json"),
                    "settings": digest(job / "settings.json"),
                }
            )
            print(group, slot, job.name, spec["frames"], flush=True)
    saved(root / "selection.json", rows)


def validate(root):
    rows = read(root / "selection.json")
    require(
        [(x["group"], x["slot"]) for x in rows]
        == [(g, i) for g, s, slots in GROUPS for i in slots],
        "槽位不符",
    )
    require(len({x["clip"] for x in rows}) == len(rows), "重复录像")
    used = reserve()
    for x in rows:
        job = root / x["group"] / x["clip"]
        require(
            x["wall"] not in used
            and digest(job / "plan.json") == x["plan"]
            and digest(job / "settings.json") == x["settings"],
            "重复牌墙或计划改变",
        )
        p = read(job / "plan.json")
        cfg = p["config"]
        require(
            x["wall"] == wall_id(p["record"]["wall"])
            and cfg["policy"] == "B11"
            and 2 * cfg["seat"] + int(cfg["rule"] == "sc") == x["slot"]
            and p["record"]["version"] == cfg["rule"] + "-v1",
            "牌墙或座位不符",
        )
        used.add(x["wall"])
    return rows


def render(root):
    for row in validate(root):
        job = (root / row["group"] / row["clip"]).resolve()
        generate.JOBS = job.parent
        if read(job / "status.json")["state"] == "done":
            continue
        print(time.ctime(), row["clip"], flush=True)
        generate.render(job)
        require(read(job / "status.json")["state"] == "done", "摄影台暂停")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["select", "render", "validate"])
    p.add_argument("root", type=Path)
    args = p.parse_args()
    {"select": select, "render": render, "validate": validate}[args.mode](args.root)
