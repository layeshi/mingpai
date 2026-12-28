"""Preselected regular and targeted rounds. Render, seal, then score the full batch."""

import argparse
import gzip
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from assessment import ROOT, read, saved
from blind import digest
from recovery_report import Study, checked, guard, predict_one, require
from replay_score import previous_walls
from stay_rounds import choose, generate, wall_id
from turn_score import ARCHIVE, predict, report, score

STUDY = Study(ROOT / "brain/evidence/vision-turn-order/revision", "v18", "v182", 233)
SLOTS = {"rounds": tuple(range(8)), "stress": (1, 3, 0, 4, 5, 6)}
STARTS = {"rounds": 2120000, "stress": 2220000}


def challenge(index, plan):
    """Only the studio chooses the glances. No recognition results or annotations."""
    events = plan["events"]
    viewer = plan["config"]["seat"]
    own = [e for e in events if e["action"] == "PLAY" and e["seat"] == viewer]
    if len(own) < 2 or sum(e["action"] == "PLAY" for e in events) < 8:
        return None
    if index in (1, 3):
        wins = [
            e
            for e in events
            if e["action"] in ("HU", "SELF")
            and e["seat"] != viewer
            and e["end"] < own[-1]["time"]
        ]
        if (index == 1 and wins and wins[0]["end"] < own[-2]["time"]) or (
            index == 3 and len(wins) >= 2
        ):
            return plan
        return None
    kinds = {0: ("PENG",), 4: ("CHI",), 5: ("GANG", "UPGRADE"), 6: ("PLAY",)}[index]
    for i, e in enumerate(events):
        if (
            e["action"] not in kinds
            or e["seat"] == viewer
            or e["end"] + 5 >= own[-1]["time"]
        ):
            continue
        side = (e["seat"] - viewer) % 4
        away = -54 if side == 1 else 54
        if index == 6:
            # Lose the throw itself, not just its landing.
            plan["glances"] = [[e["time"] - 1, e["end"] + 1.3, 12, away]]
        else:
            play = next((p for p in events[i + 1 :] if p["action"] == "PLAY"), None)
            if (
                not play
                or play["seat"] != e["seat"]
                or play["end"] + 2 >= own[-1]["time"]
            ):
                continue
            # Look away from the forming set, then back towards the receiver.
            plan["glances"] = [
                [e["time"] + 0.65, play["time"] + 0.35, 20, away],
                [play["end"], play["end"] + 2.5, 30, {1: 30, 2: 0, 3: -30}[side]],
            ]
        return plan
    return None


def prior():
    walls = previous_walls()
    for path in ("selection.json", "safety-selection.json"):
        walls.update(read(ARCHIVE.parent / path))
    walls.update(
        row["wall"] for row in read(STUDY.sources.parent / "new/selection.json")
    )
    require(len(walls) == STUDY.earlier_walls, "历史牌墙清单不完整")
    return walls


def select(root):
    guard(STUDY)
    previous = prior()
    files = []
    generate.FORMATS["evaluation"] = [1024, 576, 5]
    for group, slots in SLOTS.items():
        generate.JOBS = (root / group).resolve()
        generate.JOBS.mkdir(exist_ok=True, parents=True)
        for i in slots:
            plan = choose(i, STARTS[group], challenge if group == "stress" else None)
            wall = wall_id(plan["record"]["wall"])
            require(wall not in previous, "重复牌墙")
            previous.add(wall)
            job = next(
                (
                    f.parent
                    for f in generate.JOBS.glob("*/plan.json")
                    if read(f) == plan
                ),
                None,
            )
            if job is None:
                job = generate.create(plan, generate.window(plan, "evaluation", 0, 0))
            files.append(
                {
                    "group": group,
                    "slot": i,
                    "wall": wall,
                    "clip": job.name,
                    "plan": digest(job / "plan.json"),
                }
            )
            print("selected", group, i, job.name, flush=True)
    manifest = root / "selection.json"
    if manifest.exists():
        require(read(manifest) == files, "选样已经变化")
    else:
        saved(manifest, files)


def batch(root):
    guard(STUDY)
    data = read(root / "selection.json")
    require(
        [(r["group"], r["slot"]) for r in data]
        == [(g, i) for g in SLOTS for i in SLOTS[g]],
        "槽位不符",
    )
    walls = {r["wall"] for r in data}
    require(
        len(walls) == len(data)
        and not walls & prior()
        and len({r["clip"] for r in data}) == len(data),
        "牌墙重合",
    )
    return data


def pair(root, job, run=False):
    receipts = {}
    for version in ("v18", "v182"):
        if run:
            predict_one(root, job, version, version, STUDY)
        r = checked(job / "video.mp4", root / "sealed" / version / job.name, version)
        require(r["input"] == receipts.setdefault("input", r["input"]), "对照录像不符")
        receipts[version] = r["output"]
    folder = root / "sealed/books"
    folder.mkdir(exist_ok=True)
    target = folder / (job.name + ".json.gz")
    if run:
        with (
            gzip.open(root / "sealed/v18" / job.name / "tracks.jsonl.gz") as src,
            gzip.open(root / "sealed/v182" / job.name / "tracks.jsonl.gz") as direct,
        ):
            raw = json.dumps(
                predict(src, direct),
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
        if target.exists():
            require(gzip.decompress(target.read_bytes()) == raw, "牌谱重放与封存不符")
        else:
            temp = target.with_suffix(".tmp")
            temp.write_bytes(gzip.compress(raw, compresslevel=4, mtime=0))
            temp.replace(target)
    return dict(clip=job.name, **receipts, books=digest(target))


def verify(root, rows):
    pairs = [pair(root, root / r["group"] / r["clip"]) for r in rows]
    for key in ("input", "v18", "v182", "books"):
        require(len({p[key] for p in pairs}) == len(rows), "重复输入或输出")
    return {
        "selection": digest(root / "selection.json"),
        "freeze": digest(STUDY.sources / "frozen.sha256"),
        "previous": STUDY.earlier_walls,
        "overlap": [],
        "pairs": pairs,
    }


def render(root):
    rows = batch(root)
    with ThreadPoolExecutor(max_workers=1) as pool:
        jobs = []
        for r in rows:
            generate.JOBS = (root / r["group"]).resolve()
            job = generate.JOBS / r["clip"]
            require(digest(job / "plan.json") == r["plan"], "渲染计划已变化")
            if jobs and jobs[-1].done():
                jobs[-1].result()
            generate.render(job)
            require(read(job / "status.json")["state"] == "done", "摄影台暂停")
            print("rendered", job.name, time.ctime(), flush=True)
            jobs.append(pool.submit(pair, root, job, True))
        for task in jobs:
            task.result()
    guard(STUDY)
    proof = verify(root, rows)
    target = root / "sealed-predictions.json"
    if target.exists():
        require(read(target) == proof, "已封存批次不符")
    else:
        saved(target, proof)
    print("sealed", len(rows), flush=True)


def evaluate(root, out):
    rows = batch(root)
    proof = read(root / "sealed-predictions.json")
    require(proof == verify(root, rows), "封存输入、预测或配对发生变化")
    games = []
    for r in rows:
        group, clip = r["group"], r["clip"]
        job = root / group / clip
        data = json.loads(
            gzip.decompress((root / "sealed/books" / (clip + ".json.gz")).read_bytes())
        )
        require(digest(job / "plan.json") == r["plan"], "选样文件变动")
        g = score(job, group, data)
        require(
            g["wall"] == r["wall"]
            and 2 * g["viewer"] + (g["rule"] == "sc") == r["slot"],
            "机位或牌墙不符",
        )
        g["slot"] = r["slot"]
        games.append(g)
    guard(STUDY)
    report(out, games)
    saved(out / "predictions.json", proof)
    saved(out / "selection.json", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["select", "render", "score"])
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.mode == "select":
        select(args.root)
    elif args.mode == "render":
        render(args.root)
    else:
        evaluate(args.root, args.out or args.root / "report")
