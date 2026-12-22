"""Replay external lockstep records. Supply wall, wind and actions only to the judge."""

import argparse
import gzip
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

TILES = [s + str(i + 1) for s, n in zip("WBTFJ", (9, 9, 9, 4, 3)) for i in range(n)]


def compare(game, proc):
    script = [
        t["responses"][str(s)].replace(" ", "_") for t in game["turns"][:-1] for s in range(4)
    ]
    proc.stdin.write(" ".join(["replay", str(game["quan"]), *game["wall"], *script]) + "\n")
    proc.stdin.flush()
    lines = []
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("judge stopped")
        if line == "\n":
            break
        lines.append(line.rstrip("\n").split("\t"))
    for i, (t, row) in enumerate(zip(game["turns"], lines)):
        d = t["display"]
        if row[0] == "ERROR":
            return i, "rejected", d["action"], row[1]
        if row[0] != d["action"]:
            return i, "phase", d["action"], row[0]
        if "request" in t:
            fields = {
                "request": ([t["request"][str(s)] for s in range(4)], row[7::2]),
                "remaining": (d["tileCnt"], list(map(int, row[3:7]))),
                "canHu": (d["canHu"], list(map(int, row[8::2]))),
            }
            if "player" in d:
                fields["player"] = d["player"], int(row[1])
            if "tile" in d:
                fields["tile"] = d["tile"], TILES[int(row[2])]
        else:
            e = game["expected"]
            fans = [
                [a, int(b), int(c)] for a, b, c in (x.split(",") for x in row[13].split(";") if x)
            ]
            who = lambda x: -1 if x is None else x
            fields = {
                "winner": (who(e["winner"]), int(row[1])),
                "discarder": (who(e["discarder"]), int(row[2])),
                "robbed": (e["qianggang"], bool(int(row[3]))),
                "total": (e["fan_total"], int(row[4])),
                "scores": (e["scores"], list(map(int, row[5:9]))),
                "remaining": (d["tileCnt"], list(map(int, row[9:13]))),
                "fans": (sorted(e["fan"]), sorted(fans)),
            }
        for field, (expected, actual) in fields.items():
            if expected != actual:
                return i, field, expected, actual
    if len(lines) != len(game["turns"]):
        return len(lines), "length", len(game["turns"]), len(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("judge")
    p.add_argument("data", type=Path)
    p.add_argument("--game")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    errors, tags, ids = {}, Counter(), set()
    turns = 0
    opener = gzip.open if args.data.suffix == ".gz" else open
    with (
        opener(args.data, "rt") as f,
        subprocess.Popen(
            [args.judge], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        ) as proc,
    ):
        for line in f:
            game = json.loads(line)
            key = game["game_id"]
            if args.game and key != args.game:
                continue
            if key in ids:
                raise ValueError("duplicate " + key)
            ids.add(key)
            tags.update(game["tags"])
            turns += len(game["turns"])
            failure = compare(game, proc)
            if failure:
                errors[key] = failure
                if len(errors) <= 6:
                    print(key, failure, flush=True)
        proc.stdin.close()
    summary = {
        "games": len(ids),
        "turns": turns,
        "passed": len(ids) - len(errors),
        "failed": len(errors),
        "tags": tags,
        "sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
    }
    print(json.dumps(summary, ensure_ascii=False))
    if args.report:
        args.report.write_text(
            json.dumps(dict(summary, first_difference=errors), ensure_ascii=False, indent=2) + "\n"
        )
    if not ids or errors or proc.returncode:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
