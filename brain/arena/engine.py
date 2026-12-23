"""Reproducible one-deal matches and frozen pairing plans for mcr-v1."""

import json
import platform
import random
import subprocess
import time
from hashlib import sha256
from itertools import permutations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TILES = [s + str(i + 1) for s, n in zip("WBTFJ", (9, 9, 9, 4, 3)) for i in range(n)]
VERSIONS = {"B0": "random-1", "B1": "links-1", "B2": "shape-live-1", "B3":"lookahead-1","B4":"defense-1",
            "B10":"attack-1", "B11":"balance-1"}
RULE = "mcr-v1"


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def number(*keys):
    return int(digest(keys)[:8], 16)


def wall(seed, group):
    tiles = TILES * 4
    random.Random(digest(["judge", seed, group])).shuffle(tiles)
    return tiles


def freeze(
    binary,
    candidate="B2",
    reference="B1",
    opponents=None,
    count=2,
    mode=4,
    seed=42,
    rule=RULE,
    limit=500,
    training_walls=None,
    tuned_opponents=None,
    held_out=None,
):
    if opponents is None:
        opponents = ["B0", "B1", "B2"]
    if (
        rule != RULE
        or not isinstance(opponents, list)
        or len(opponents) != 3
        or any(v not in VERSIONS for v in [candidate, reference, *opponents])
    ):
        raise ValueError("仅支持复式国标及 B0–B4、B10 和 B11")
    if (
        type(count) != int
        or not 1 <= count <= 100
        or type(seed) != int
        or not 0 <= seed < 2**31
        or type(mode) != int
        or mode not in (4, 24)
    ):
        raise ValueError("请使用 1–100 副独立牌墙、四座或全排列及非负 31 位种子")
    if type(limit) != int or not 1 <= limit <= 500:
        raise ValueError("单次决策预算须在 1–500 毫秒之间")
    for items in (training_walls, tuned_opponents, held_out):
        if items is not None and (
            not isinstance(items, list) or any(not isinstance(x, str) or not x for x in items)
        ):
            raise ValueError("样本或对手登记格式错误")
    return {
        "rule": rule,
        "candidate": candidate,
        "reference": reference,
        "opponents": opponents,
        "count": count,
        "mode": mode,
        "seed": seed,
        "limit": limit,
        "versions": VERSIONS.copy(),
        "binary": sha256(Path(binary).read_bytes()).hexdigest(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "metric": "paired_net_per_deal",
        "ci": "wall-bootstrap-2000-seed-17",
        "adaptation": "none",
        "stop": "fixed_walls",
        "games": count * mode * 2,
        "threads": 1,
        "game_timeout": 10,
        "split": "development",
        "training_walls": training_walls or [],
        "tuned_opponents": tuned_opponents or [],
        "held_out": held_out or [],
        "corpus": sha256((ROOT / "fixtures/corpus.json").read_bytes()).hexdigest(),
        "audit_binary": sha256(Path(binary).with_name("mingju_audit").read_bytes()).hexdigest(),
    }


def plan(cfg):
    layouts = (
        list(permutations(range(4)))
        if cfg["mode"] == 24
        else [tuple((s - k) % 4 for s in range(4)) for k in range(4)]
    )
    for group in range(cfg["count"]):
        tiles = wall(cfg["seed"], group)
        for j, layout in enumerate(layouts):
            pair = group * cfg["mode"] + j
            for side in (0, 1):
                roster = [cfg["reference" if side else "candidate"], *cfg["opponents"]]
                yield {
                    "id": pair * 2 + side,
                    "group": group,
                    "pair": pair,
                    "side": side,
                    "seat": layout.index(0),
                    "layout": list(layout),
                    "policies": [roster[k] for k in layout],
                    "seeds": [number("player", cfg["seed"], group, j, s) for s in range(4)],
                    "wall": digest(tiles),
                    "wind": group % 4,
                    "rule": cfg["rule"],
                    "limit": cfg["limit"],
                }


def parse_game(raw):
    frames = []
    for line in raw.rstrip("\n").splitlines():
        row = line.split("\t")
        if row[0] == "ERROR":
            raise ValueError(f"第 {len(frames)} 步 {row[1]}")
        if row[0] in ("HU", "HUANG"):
            return {
                "frames": frames,
                "winner": int(row[1]),
                "payer": int(row[2]),
                "robbed": bool(int(row[3])),
                "fan": int(row[4]),
                "scores": list(map(int, row[5:9])),
                "left": list(map(int, row[9:13])),
                "fans": [x.split(",") for x in row[13].split(";") if x],
            }
        players = []
        for s in range(4):
            req, fan, hand, legal, choice, reason, us, packs = row[7 + s * 8 : 15 + s * 8]
            players.append(
                {
                    "request": req,
                    "fan": int(fan),
                    "hand": [hand[i : i + 2] for i in range(0, len(hand), 2)],
                    "legal": legal.rstrip(";").split(";"),
                    "action": choice,
                    "reason": reason,
                    "us": int(us),
                    "packs": [x for x in packs.split(";") if x],
                }
            )
        frames.append(
            {
                "step": len(frames),
                "phase": row[0],
                "actor": int(row[1]),
                "tile": TILES[int(row[2])] if int(row[2]) >= 0 else None,
                "left": list(map(int, row[3:7])),
                "players": players,
            }
        )
    raise ValueError("裁判缺少终局记录")


def play(binary, cfg, job, branch=None):
    tiles = wall(cfg["seed"], job["group"])
    if digest(tiles) != job["wall"]:
        raise ValueError("牌墙与清单不一致")
    args = ["play", str(job["wind"])]
    for policy, seed in zip(job["policies"], job["seeds"]):
        args.extend([policy[1:], str(seed)])
    step, seat, action = branch or (-1, -1, "-")
    args.extend([str(step), str(seat), action.replace(" ", "_"), *tiles])
    start = time.monotonic()
    p = subprocess.run(
        [binary],
        input=" ".join(args) + "\n",
        text=True,
        capture_output=True,
        timeout=cfg["game_timeout"],
        check=True,
    )
    result = parse_game(p.stdout)
    result["payments"] = [
        {
            "payer": i,
            "recipient": result["winner"],
            "amount": -score,
            "step": len(result["frames"]) - 1,
        }
        for i, score in enumerate(result["scores"])
        if score < 0
    ]
    result.update(wall=tiles, job=job, elapsed=time.monotonic() - start)
    return result


def summarize(game):
    job = game["job"]
    seat = job["seat"]
    score = game["scores"][seat]
    rank = 1 + sum(v > score for v in game["scores"]) + (game["scores"].count(score) - 1) / 2
    frames = game["frames"]
    times = [p["us"] for f in frames for p in f["players"]]
    return {
        "score": score,
        "rank": rank,
        "scores": game["scores"],
        "winner": game["winner"],
        "payer": game["payer"],
        "elapsed": game["elapsed"],
        "steps": len(frames),
        "max_us": max(times),
        "timeout": sum(t > job["limit"] * 1000 for t in times),
        "actions": [f["players"][seat]["action"] for f in frames],
    }


def divergence(left, right):
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    return min(len(left), len(right)) if len(left) != len(right) else None
