"""Reproducible development exams. No dependencies for internal or imported runs."""

import json
import sys
import time
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import fmean

from external.exam import paired, play, require, validate_sources, wall

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "arena"))
from stats import estimate


def dump(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf8",
    )


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def summarize(rows, count):
    require(
        len(rows) == count and len({r["wall"] for r in rows}) == count, "牌墙缺失或重复"
    )
    pairs = []
    delta = []
    for row in rows:
        p = row["pairs"]
        require([x["seat"] for x in p] == list(range(4)), "缺少轮座")
        for x in p:
            require(x["delta"] == x["a"]["net"] - x["b"]["net"], "分差异常")
            require(max(x["a"]["peak_us"], x["b"]["peak_us"]) <= 500000, "存在超时")
        delta.append(fmean(x["delta"] for x in p))
        pairs.extend(p)

    def stats(side):
        losses = sum(x[side]["loss"] for x in pairs)
        return {
            "net": fmean(x[side]["net"] for x in pairs),
            "win": fmean(x[side]["win"] for x in pairs),
            "loss": losses / len(pairs),
            "cost": sum(x[side]["cost"] for x in pairs) / losses if losses else None,
            "peak_us": max(x[side]["peak_us"] for x in pairs),
        }

    return dict(
        estimate(delta), walls=count, games=8 * count, a=stats("a"), b=stats("b")
    )


def review(binary, record):
    validate_sources([record])
    policy = "CS2" if record["version"] == "cs-v2" else "B11"
    result = play(binary, record["rule"], record["wall"], policy, -1, record=record)
    # Only the explicitly selected seat is taken over. Preserve simultaneous replies
    # up to the fork, then let the three local controls make all future decisions.
    for s, steps in enumerate(result["views"]):
        v = next((v for v in steps if v["actual"] != v["brain"]), None)
        if v:
            branch = play(
                binary,
                record["rule"],
                record["wall"],
                policy,
                s,
                record=record,
                branch=(v["step"], s, v["brain"]),
            )
            v["branch"] = branch["scores"][s]
    return {k: record[k] for k in ("rule", "version", "kind", "id", "origin")} | result | {"reviewer": policy}


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    manifest = {
        "binary": digest(args.binary),
        "rule": args.rule,
        "seed": args.seed,
        "count": None if args.records else args.count,
        "reference": "record" if args.records else args.reference,
        "opponents": ["base"] * 3,
        "limit_ms": 500,
        "split": "development",
        "seconds": args.seconds,
        "source": {
            str(p.relative_to(ROOT)): digest(p)
            for p in [
                Path(__file__).resolve(),
                ROOT / "lab/blind_replay.cpp",
                ROOT / "arena/stats.py",
                *sorted((ROOT / "lab/external").glob("*.py")),
            ]
        },
    }
    dump(out / "plan.json", manifest)

    def check():
        require(time.monotonic() - started < args.seconds, "超过运行预算")

    if args.records:
        require(not args.upstream and args.reference == "B10", "导入模式只核对原记录")
        data = [
            json.loads(line)
            for line in args.records.read_text().splitlines()
            if line.strip()
        ]
        require(
            data
            and all(isinstance(x, dict) and x.get("rule") == args.rule for x in data),
            "空记录或玩法不一致",
        )
        validate_sources(data)
        cases = []
        for game in data:
            check()
            cases.append(review(args.binary, game))
        report = {
            "rule": args.rule,
            "reference": "record",
            "cases": cases,
            "source_hash": digest(args.records),
        }
    else:
        require(1 <= args.count <= 1000, "墙数应为1至1000")
        agent = None
        native = None
        if args.reference == "ONNX":
            require(args.rule == "sc" and args.upstream, "外部模型需要四川项目")
            from external.sichuan import Sichuan

            agent = Sichuan(args.upstream)
            tiles, raw, native = agent.native(args.seed)
        elif args.upstream:
            require(args.rule == "cs", "请为四川外部模型指定 ONNX")
            from external.changsha import native as generate

            tiles, raw, native = generate(args.upstream, args.seed, args.binary)
        else:
            tiles = wall(args.seed)
        if native:
            dump(out / "native.json", raw)
        example = play(args.binary, args.rule, tiles, args.reference, 0, agent)
        dump(out / "example.jsonl", example)
        case = review(args.binary, example)
        case.update(label="独立示例 · 依明局桌规重打", focus=0)
        rows = []
        with (out / "walls.jsonl").open("w") as log:
            for seed in range(args.seed + 1, args.seed + 1 + args.count):
                check()
                w = wall(seed)
                require(w != tiles, "示例墙混入对照")
                row = {
                    "seed": seed,
                    "wall": sha256(bytes(w)).hexdigest(),
                    "pairs": paired(
                        args.binary, args.rule, w, "B11", args.reference, agent
                    ),
                }
                rows.append(row)
                print(json.dumps(row, separators=(",", ":")), file=log, flush=True)
        summary = summarize(rows, args.count)
        # Rebuild the largest loss using only its seed. The branch must reproduce
        # the candidate score given deterministic opponents and identical seats.
        cases = [case]
        seed, pair = min(
            ((row["seed"], pair) for row in rows for pair in row["pairs"]),
            key=lambda item: item[1]["delta"],
        )
        if pair["delta"] < 0:
            seat = pair["seat"]
            game = play(args.binary, args.rule, wall(seed), args.reference, seat, agent)
            loss = review(args.binary, game)
            first = next((x for x in loss["views"][seat] if "branch" in x), None)
            require(
                first
                and first["step"] == pair["first"]
                and first["branch"] == pair["a"]["net"]
                and game["scores"][seat] == pair["b"]["net"],
                "退步盘重放不符",
            )
            loss.update(label=f"最大退步 · 种子 {seed}", focus=seat)
            cases.append(loss)
        print(args.rule, summary, flush=True)
        report = {
            "rule": args.rule,
            "reference": args.reference,
            "cases": cases,
            "summary": summary,
            "native": native,
        }
    check()
    report.update(
        elapsed=round(time.monotonic() - started, 3),
        files={p.name: digest(p) for p in out.iterdir() if p.is_file()},
    )
    dump(out / "report.json", report)
    (out / "report.sha256").write_text(digest(out / "report.json") + "\n")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("rule", choices=["cs", "sc"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--reference", choices=["B10", "ONNX"], default="B10")
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--seconds", type=int, default=180)
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--records", type=Path, help="one regional record per line")
    args = parser.parse_args()
    try:
        run(args)
    except FileExistsError:
        raise
    except Exception as error:
        if args.out.is_dir():
            dump(args.out / "failed.json", {"error": str(error)})
        raise
