"""Desktop-only regional judge coordinator. Wall order is deal/draw first, tail last."""

import random
import subprocess
import time
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256

RULES = ("cs", "sc")
CODES = [f"{s}{n}" for s in "WBT" for n in range(1, 10)]


def wall(seed):
    tiles = list(range(27)) * 4
    random.Random(seed).shuffle(tiles)
    return tiles


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def validate_sources(records):
    ids, walls = set(), set()
    for record in records:
        require(isinstance(record, dict), "记录须为对象")
        require(
            record.get("rule") in RULES
            and (record.get("version") == record["rule"] + "-v1"
                 or (record["rule"] == "cs" and record.get("version") == "cs-v2")),
            "桌规不支持",
        )
        require(
            record.get("split") == "development" and record.get("authorized") is True,
            "仅接收获准开发样本",
        )
        require(
            record.get("kind") in ("ai", "human", "mixed", "simulation"), "来源类型缺失"
        )
        for k in ("origin", "id"):
            require(
                isinstance(record.get(k), str) and record[k].strip(), "缺少来源或原盘号"
            )
        tiles = record.get("wall")
        require(
            isinstance(tiles, list)
            and len(tiles) == 108
            and all(type(t) == int for t in tiles)
            and sorted(tiles) == sorted(list(range(27)) * 4),
            "须有完整可核验的108张牌墙",
        )
        key = (record["origin"], record["id"])
        require(key not in ids and tuple(tiles) not in walls, "重复原盘或牌墙")
        ids.add(key)
        walls.add(tuple(tiles))
        require(
            isinstance(record.get("moves"), list) and 0 < len(record["moves"]) <= 350,
            "缺少动作",
        )
        for row in record["moves"]:
            require(
                isinstance(row, list)
                and len(row) == 4
                and all(isinstance(a, str) and a for a in row),
                "缺少响应，不能补作过牌",
            )
        scores = record.get("scores")
        require(
            isinstance(scores, list)
            and len(scores) == 4
            and all(type(s) == int for s in scores)
            and sum(scores) == 0
            and isinstance(record.get("ledger"), list)
            and all(
                isinstance(row, list)
                and len(row) == 4
                and all(type(x) == int for x in row[:3])
                and isinstance(row[3], str)
                for row in record["ledger"]
            ),
            "缺少结算",
        )


@contextmanager
def judge(binary, rule, tiles, policy, seat):
    require(
        rule in (*RULES, "cs-v2")
        and (policy in ("B10", "B11", "B12", "B13", "B14", "base")
             or (policy == "B15" and rule == "sc")
             or (policy == "CS2" and rule == "cs-v2"))
        and seat in range(-1, 4),
        "玩法或策略无效",
    )
    require(len(tiles) == 108 and all(type(t) == int for t in tiles), "牌墙无效")
    with subprocess.Popen(
        [binary],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as proc:

        def send(values):
            proc.stdin.write("\t".join(map(str, values)) + "\n")
            proc.stdin.flush()

        send([rule, policy, seat, *reversed(tiles)])

        def advance(actions=None):
            if actions is not None:
                send(actions)
            line = proc.stdout.readline()
            if not line:
                raise ValueError(proc.stderr.read() or "裁判异常退出")
            row = line.rstrip("\n").split("\t")
            if row[0] == "END":
                ledger = []
                for item in row[5:]:
                    src, dst, amount, kind = item.split(",")
                    ledger.append([int(src), int(dst), int(amount), kind])
                require(proc.wait(timeout=3) == 0, "裁判未正常结束")
                return {"scores": list(map(int, row[1:5])), "ledger": ledger}
            require(row[0] == "STEP" and len(row) == 45, "非法裁判输出")
            players = []
            for s in range(4):
                hand, seen, tile, lack, out, legal, action, reason, us, packs = row[
                    5 + 10 * s : 15 + 10 * s
                ]
                players.append(
                    {
                        "hand": hand,
                        "seen": seen,
                        "tile": int(tile),
                        "lack": int(lack),
                        "out": bool(int(out)),
                        "legal": legal[:-1].split(";"),
                        "brain": action,
                        "reason": reason,
                        "us": int(us),
                        "packs": [
                            list(map(int, x.split(","))) for x in packs.split(";") if x
                        ],
                    }
                )
            return {
                "step": int(row[1]),
                "phase": row[2],
                "actor": int(row[3]),
                "left": int(row[4]),
                "players": players,
            }

        try:
            yield advance
        finally:
            if proc.poll() is None:
                proc.kill()


def own_view(frame, s):
    # Other hands, recommendations and responses must never cross this boundary.
    players = frame["players"]
    v = players[s]
    return {k: frame[k] for k in ("step", "actor", "phase", "left")} | {
        "seat": s,
        "hand": v["hand"],
        "tile": v["tile"],
        "seen": v["seen"],
        "legal": v["legal"],
        "packs": [p["packs"] for p in players],
        "lack": [p["lack"] for p in players],
        "out": [p["out"] for p in players],
        "sizes": [sum(map(int, p["hand"])) for p in players],
    }


def play(binary, rule, tiles, policy, seat, agent=None, record=None, branch=None):
    """branch=(step, seat, new action). Stop feeding historical moves after that decision."""
    if agent is not None:
        require(
            rule == "sc" and policy == "ONNX" and record is None, "模型只适用于四川重赛"
        )
        agent.reset()
    elif policy == "ONNX":
        raise ValueError("缺少四川模型")
    views = [[] for _ in range(4)]
    moves = []
    peak = 0
    focus = -1 if record and not branch else seat
    require(
        branch is None
        or (record and seat == branch[1] and 0 <= branch[0] < len(record["moves"])),
        "分支无效",
    )
    if record and record.get("version") == "cs-v2":
        rule = "cs-v2"
    with judge(binary, rule, tiles, "base" if agent else policy, focus) as advance:
        frame = advance()
        while "scores" not in frame:
            i = frame["step"]
            if record and (branch is None or i <= branch[0]):
                require(i < len(record["moves"]), f"第 {i} 步缺失")
                actions = record["moves"][i].copy()
                if branch and i == branch[0]:
                    actions[seat] = branch[2]
            else:
                actions = [p["brain"] for p in frame["players"]]
                if agent:
                    v = own_view(frame, seat)
                    start = time.perf_counter_ns()
                    actions[seat] = agent.choose(v)
                    peak = max(peak, (time.perf_counter_ns() - start) // 1000)
            for s, p in enumerate(frame["players"]):
                require(
                    actions[s] in p["legal"], f"第 {i} 步座位 {s} 非法响应 {actions[s]}"
                )
                if record and not branch and len(p["legal"]) > 1:
                    views[s].append(
                        own_view(frame, s)
                        | {
                            "brain": p["brain"],
                            "reason": p["reason"],
                            "actual": actions[s],
                        }
                    )
                if not agent or s != seat:
                    peak = max(peak, p["us"])
            require(peak <= 500000, "决策超过500毫秒")
            moves.append(actions)
            frame = advance(actions)
    if record and not branch:
        require(len(moves) == len(record["moves"]), "终局后仍有动作")
        require(
            frame["scores"] == record["scores"] and frame["ledger"] == record["ledger"],
            "原局得分或逐笔结算不一致",
        )
        choices = [v for values in views for v in values]
        return frame | {
            "views": views,
            "choices": len(choices),
            "same": sum(v["actual"] == v["brain"] for v in choices),
            "groups": dict(Counter(v["actual"].split()[0] for v in choices)),
        }
    return frame | {
        "rule": "cs" if rule == "cs-v2" else rule,
        "version": rule if rule == "cs-v2" else rule + "-v1",
        "origin": "mingju-local",
        "kind": "simulation",
        "authorized": True,
        "split": "development",
        "id": sha256(bytes(tiles)).hexdigest()[:16],
        "wall": tiles,
        "moves": moves,
        "policy": policy,
        "seat": seat,
        "peak_us": peak,
    }


def replay(binary, record):
    validate_sources([record])
    return play(binary, record["rule"], record["wall"], "B11", -1, record=record)


def outcome(game, seat):
    hu = [x for x in game["ledger"] if x[3] in ("SELF", "HU", "ROB")]
    losses = [x[2] for x in hu if x[0] == seat and x[3] != "SELF"]
    return {
        "net": game["scores"][seat],
        "win": any(x[1] == seat for x in hu),
        "loss": bool(losses),
        "cost": sum(losses),
        "peak_us": game["peak_us"],
    }


def paired(binary, rule, tiles, a, b, model=None):
    pairs = []
    for s in range(4):
        x, y = [
            play(binary, rule, tiles, p, s, model if p == "ONNX" else None)
            for p in (a, b)
        ]
        first = next(
            (i for i, (u, v) in enumerate(zip(x["moves"], y["moves"])) if u[s] != v[s]),
            None,
        )
        pairs.append(
            {
                "seat": s,
                "a": outcome(x, s),
                "b": outcome(y, s),
                "delta": x["scores"][s] - y["scores"][s],
                "first": first,
            }
        )
    return pairs
