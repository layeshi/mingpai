"""Select and render whole Changsha games. This controller never imports the recognizer."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
HOME = ROOT / "build/companion/v13"
sys.path.insert(0, str(ROOT / "brain/virtual"))
import generate
import plan

FORMAT = [1024, 576, 5]
META = ("plan.json", "settings.json", "events.json", "record.json")
SPECIAL = ("repeat", "claimed", "concealed", "upgrade")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def seal(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write((json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
        tmp.flush()
        os.fsync(tmp.fileno())
        os.fchmod(tmp.fileno(), 0o400)
        os.link(tmp.name, path)


def check(condition, why):
    if not condition:
        raise ValueError(why)


def wall_id(cards):
    check(sorted(cards) == sorted(list(range(27))*4), "invalid wall")
    return hashlib.sha256(bytes(cards)).hexdigest()


def exclusions():
    prior = read(ROOT / "brain/evidence/vision-v23/excluded-walls.json")
    old = set(prior["walls"])
    check(len(old) == prior["count"] == 326, "history changed")
    rows = read(ROOT / "build/v23/blind/selection.json")
    check(len(rows) == 20, "incomplete v23")
    old.update(r["wall"] for r in rows)
    for folder, names in (("companion", ("finder_v24", "faces_v24")), ("v23", ("action_v23", "strip_v23"))):
        for name in names:
            meta = read(ROOT / "build" / folder / "weights" / (name + ".meta.json"))
            for key in ("train_walls", "calibration_walls"):
                old.update(meta[key])
            old.update(meta.get("v07_train", []))
    for base in (ROOT / "build", ROOT / "outputs/virtual-table"):
        for path in base.rglob("record.json"):
            if not path.is_relative_to(HOME) and path.with_name("video.mp4").exists():
                cards = read(path).get("wall")
                if cards and len(cards) == 108:
                    old.add(wall_id(cards))
    return sorted(old)


def runtime():
    paths = [*sorted((ROOT / "brain/virtual").glob("*.py")), plan.binary("cs-v1"),
             ROOT / "brain/arena/live_table.py", ROOT / "src/base.py"]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def slots():
    yield "dev", "natural", 6130000, 0
    for i, name in enumerate(SPECIAL):
        yield "special", name, 6200000 + 10000*i, (i+1) % 4
    for i in range(10):
        yield "blind", f"long-{i:02}", 6500000 + 10000*i, i % 4


def match(game, name, viewer):
    events = game["events"]
    own = [e for e in events if e["seat"] == viewer]
    plays = [e for e in own if e["action"] == "PLAY"]
    if name == "repeat":
        pairs = [(a, b) for a, b in zip(events, events[1:]) if a["action"] == "DRAW"
                 and b["action"] == "PLAY" and a["seat"] == b["seat"] == viewer
                 and a["time"] > plays[0]["end"] and b["end"] < plays[-1]["time"]] if plays else []
        if len(plays) < 10 or len(pairs) < 4 or sum(e["action"] in ("CHI", "PENG") for e in own) < 2:
            return False
        game["glances"] = [[a["time"] - 1, b["end"] + 1, 12, yaw]
                           for (a, b), yaw in zip((pairs[0], pairs[1], pairs[-1]), (60, 60, -60))]
        return True
    if name in ("claimed", "concealed", "upgrade"):
        return any(e["seat"] == viewer and e["end"] < plays[-1]["time"] and (
            (e["action"] == "UPGRADE" and name == "upgrade") or
            (e["action"] in ("BU", "OPEN") and name != "upgrade"
             and (e["source"] == viewer) == (name == "concealed"))
        ) for e in own) if plays else False
    return len(plays) >= 10


def select(group, name, start, seat, old):
    for seed in range(start, start + 10000):
        key = wall_id(plan.wall(seed))
        bucket = int(key[:8], 16) % 10
        if key in old or not (bucket == 9 if group == "blind" else bucket in (7, 8)):
            continue
        game = plan.build_legacy(dict(rule="cs", seat=seat, seed=seed, motion=seed+1,
                                     camera=seed+2, visual=seed+3, layout="natural",
                                     room="random", style="random", light="random"))
        if match(game, name, seat):
            check(key == wall_id(game["record"]["wall"]), "wall changed")
            return key, game
    raise RuntimeError(f"no qualifying seed for {name}")


def prepare():
    registration = HOME / "registration.json"
    if not registration.exists():
        seal(registration, dict(runtime=runtime(), excluded=exclusions(), slots=list(slots()),
                                selector=sha(Path(__file__)), format=FORMAT))
    reg = read(registration)
    check(reg["runtime"] == runtime() and reg["selector"] == sha(Path(__file__)), "registration drift")
    used = set(reg["excluded"])
    rows = []
    generate.FORMATS["evaluation"] = FORMAT
    for group, name, start, seat in slots():
        receipt = HOME / "selection" / (name + ".json")
        if not receipt.exists():
            key, game = select(group, name, start, seat, used)
            generate.JOBS = HOME / group
            job = generate.create(game, generate.window(game, "evaluation", 0, 0))
            turns = sum(e["action"] == "PLAY" and e["seat"] == seat for e in game["events"])
            seal(receipt, dict(group=group, name=name, clip=job.name, wall=key, turns=turns,
                               frames=read(job/"settings.json")["frames"],
                               meta={n: sha(job/n) for n in META}))
        row = read(receipt)
        job = HOME / group / row["clip"]
        check(row["wall"] not in used and row["name"] == name and row["group"] == group
              and row["meta"] == {n: sha(job/n) for n in META}, "selection mismatch")
        used.add(row["wall"])
        rows.append(row)
        print(group, name, row["clip"], row["turns"], row["frames"], flush=True)
    check(sum(r["turns"] for r in rows if r["group"] == "blind") >= 100, "too few turns")
    if not (HOME/"selection.json").exists():
        seal(HOME/"selection.json", rows)
    check(rows == read(HOME/"selection.json"), "roster changed")


if __name__ == "__main__":
    HOME.mkdir(exist_ok=True, parents=True)
    with (HOME/"prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare()
