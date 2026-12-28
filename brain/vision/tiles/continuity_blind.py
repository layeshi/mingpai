"""Recognize the shared anonymous video once, seal both books, then score all jobs."""

import argparse
import gzip
import json
from pathlib import Path

from assessment import ROOT, read, saved
from blind import digest
from continuity_rounds import validate
from continuity_score import predict, report, score
from recovery_report import Study, checked, guard, predict_one, require

STUDY = Study(ROOT / "brain/evidence/vision-continuity/revision", "v182", "v183", 266)


def batch(root):
    guard(STUDY)
    rows = read(root / "selection.json")
    require(rows == read(STUDY.sources / "selection.json"), "与锁定选样不同")
    validate(rows, revision=True)
    return rows


def sealed(root, row, run=False):
    clip = row["clip"]
    job = root / row["group"] / clip
    require(digest(job / "plan.json") == row["plan"], "计划发生变化")
    require(read(job / "status.json")["state"] == "done", "视频未完成")
    # Only the video goes to an isolated copy of the frozen observer.
    if run:
        predict_one(root, job, "v182", "v182", STUDY)
    folder = root / "sealed/v182" / clip
    receipt = checked(job / "video.mp4", folder, "v182")
    target = folder / "both.json.gz"
    if run:
        with gzip.open(folder / "tracks.jsonl.gz") as stream:
            raw = json.dumps(
                predict(stream),
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ).encode()
        if target.exists():
            require(gzip.decompress(target.read_bytes()) == raw, "两版牌谱重放不符")
        else:
            tmp = target.with_suffix(".tmp")
            tmp.write_bytes(gzip.compress(raw, compresslevel=4, mtime=0))
            tmp.replace(target)
    return {
        "clip": clip,
        "input": receipt["input"],
        "observations": receipt["output"],
        "books": digest(target),
        "annotations": digest(job / "frames.jsonl"),
    }


def verify(root, rows):
    pairs = [sealed(root, row) for row in rows]
    for key in ("input", "observations", "books"):
        require(len({p[key] for p in pairs}) == len(rows), "输入或输出重复")
    return {
        "selection": digest(root / "selection.json"),
        "freeze": digest(STUDY.sources / "frozen.sha256"),
        "previous": STUDY.earlier_walls,
        "overlap": [],
        "pairs": pairs,
    }


def seal(root, group=None):
    rows = batch(root)
    for row in rows:
        if not group or row["group"] == group:
            sealed(root, row, True)
    guard(STUDY)
    if group:
        return
    proof = verify(root, rows)
    target = root / "sealed-predictions.json"
    if target.exists():
        require(read(target) == proof, "已封存记录变化")
    else:
        saved(target, proof)
    print("sealed", len(rows), flush=True)


def evaluate(root, out):
    rows = batch(root)
    proof = read(root / "sealed-predictions.json")
    require(proof == verify(root, rows), "录像、观测、标注、选样或封存牌谱变化")
    games = []
    for row in rows:
        group, clip = row["group"], row["clip"]
        with gzip.open(root / "sealed/v182" / clip / "both.json.gz") as stream:
            data = json.load(stream)
        g = score(root / group / clip, group, data)
        require(
            g["wall"] == row["wall"]
            and 2 * g["viewer"] + (g["rule"] == "sc") == row["slot"],
            "机位或牌墙不符",
        )
        games.append(g)
    guard(STUDY)
    report(out, games)
    saved(out / "predictions.json", proof)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("predict", "score"))
    cli.add_argument("root", type=Path)
    cli.add_argument(
        "--group",
        choices=("rounds", "repeat", "stress"),
        help="先识别到齐的一批，不开分",
    )
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.mode == "predict":
        seal(args.root, args.group)
    elif args.group:
        cli.error("须整批封存后统一开分")
    else:
        evaluate(args.root, args.out or args.root / "report")
