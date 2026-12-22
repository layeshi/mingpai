"""Local development only. Each transaction covers a whole wall, all seats and policies."""

import argparse
import fcntl
import gzip
import json
import math
import os
import platform
import statistics
import sys
import time
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "arena"))
import engine
from store import read, save


@contextmanager
def budget(root, plan, seconds):
    if not 0 < seconds <= 1800 or not math.isfinite(seconds):
        raise ValueError("explicit bounded local time required")
    root.mkdir(exist_ok=True, parents=True)
    with (root / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / "ledger.json"
        if not path.exists():
            save(path, {"plan": plan, "seconds": seconds, "used": 0, "history": []})
        state = read(path)
        if state["plan"] != plan or state["seconds"] != seconds:
            raise ValueError("changed experiment")
        if state.get("started"):
            state["history"].append("interrupted")
            state["used"] += max(0, time.time() - state.pop("started"))
        state["started"] = time.time()
        save(path, state)
        start = time.monotonic()

        def check():
            if (root / "pause").exists():
                raise InterruptedError("paused")
            remaining = seconds - state["used"] - (time.monotonic() - start)
            if remaining <= 0:
                raise TimeoutError("exhausted")
            return remaining

        try:
            yield check
            state["history"].append("complete")
        except BaseException as e:
            state["history"].append(str(e) or type(e).__name__)
            raise
        finally:
            state.pop("started")
            state["used"] += time.monotonic() - start
            save(path, state)


def run(binary, root, seconds, count, seed=741):
    models = Path(os.environ["MINGJU_MODELS"])
    manifest = read(models / "manifest.json")
    required = {"s0-16.bin", "s1-16.bin", "s2-16.bin", "s2-8.bin"}
    if set(manifest) != required:
        raise ValueError("incomplete model inventory")
    for name, item in manifest.items():
        if sha256((models / name).read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("weights changed")
    cfg = engine.freeze(
        binary, count=count, seed=seed, opponents=["B1", "B2", "B2"], held_out=["B4"]
    )
    variants = {
        "A": 2,
        "B": 3,
        "risk": 4,
        "C": 7,
        "single": 5,
        "ensemble": 8,
        "int8": 9,
    }
    plan = {
        "cfg": cfg,
        "games": count * 4 * len(variants),
        "script": sha256(Path(__file__).read_bytes()).hexdigest(),
        "models": manifest,
        "variants": variants,
        "device": platform.node(),
        "cost": 0,
        "parent": "B2",
        "hypothesis": "compare paired net against B2",
        "stop": "time, pause or fixed walls",
    }
    with budget(root, plan, seconds) as check:
        for g in range(count):
            path = root / f"wall-{g}.json"
            if path.exists():
                saved = read(path)
                if len(saved) != 4 or any(set(pair) != set(variants) for pair in saved):
                    raise ValueError("incomplete wall")
                for i, pair in enumerate(saved):
                    for name, row in pair.items():
                        replay = root / f"{4 * g + i}-{name}.json.gz"
                        if sha256(replay.read_bytes()).hexdigest() != row["replay"]:
                            raise ValueError("replay changed")
                continue
            records = []
            for j in engine.plan(cfg):
                if j["group"] != g or j["side"]:
                    continue
                pair = {}
                for name, p in variants.items():
                    job = dict(j, policies=j["policies"].copy())
                    job["policies"][j["seat"]] = f"B{p}"
                    game = engine.play(
                        binary, dict(cfg, game_timeout=min(10, check())), job
                    )
                    s = engine.summarize(game)
                    reasons = [
                        f["players"][job["seat"]]["reason"] for f in game["frames"]
                    ]
                    s["fallback"] = sum(r.startswith("fallback") for r in reasons)
                    with gzip.open(root / f"{job['pair']}-{name}.json.gz", "wt") as f:
                        json.dump(game, f)
                    s["replay"] = sha256(
                        (root / f"{job['pair']}-{name}.json.gz").read_bytes()
                    ).hexdigest()
                    s["divergence"] = engine.divergence(
                        pair.get("A", s)["actions"], s["actions"]
                    )
                    pair[name] = s
                records.append(pair)
            check()
            save(path, records)
        walls = [read(root / f"wall-{g}.json") for g in range(count)]
        summary = {}
        for name in variants:
            rows = [pair[name] for w in walls for pair in w]
            deltas = [
                statistics.mean(pair[name]["score"] - pair["A"]["score"] for pair in w)
                for w in walls
            ]
            summary[name] = {
                "net": statistics.mean(r["score"] for r in rows),
                "paired": deltas,
                "sd": statistics.stdev(deltas) if count > 1 else None,
                "worst_pair": min(
                    range(len(rows)),
                    key=lambda i: rows[i]["score"] - walls[i // 4][i % 4]["A"]["score"],
                ),
                "first_differences": [r["divergence"] for r in rows],
                "timeouts": sum(r["timeout"] for r in rows),
                "fallback": sum(r["fallback"] for r in rows),
                "max_us": max(r["max_us"] for r in rows),
                "seconds": round(sum(r["elapsed"] for r in rows), 2),
            }
        save(
            root / "report.json",
            {"walls": count, "seed": seed, "split": "development", "summary": summary},
        )
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--walls", type=int, default=3)
    a = parser.parse_args()
    run(a.binary, a.root, a.seconds, a.walls)
