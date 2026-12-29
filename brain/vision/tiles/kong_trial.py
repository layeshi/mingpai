"""Development replay only. Never revise V21's sealed books or release metrics."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import subprocess

import cv2

from assessment import read, saved
from blind import digest
from kong_recheck import KongRecheck
from public_audit import (
    HOME,
    bag,
    changed_positions,
    checked_inputs,
    tracks,
    observations,
    verify_transfers,
)
from public_blind import verify
from public_evidence import ARCHIVE, packed
from public_observer import ENABLED
from resume_score import score


def project(data):
    engine = KongRecheck()
    counts = Counter()
    changed = {}
    evidence = []
    lines = data.splitlines(keepends=True)
    for i, line in enumerate(lines):
        r = json.loads(line)
        q = engine.step(r)
        counts.update(
            frames=1,
            before=int(r["memory"]["conflict"]),
            after=int(q["memory"]["conflict"]),
        )
        if r is q:
            continue
        first, last = [bag(x["memory"]["items"]) for x in (r, q)]
        if (
            last - first
            or (first - last).total() != 1
            or any(k[0] != "meld" for k in (first - last))
            or q["memory"]["turn"]["state"] == "ready"
            or r["frame"] != i
        ):
            raise ValueError("实验越过副露单项去重的边界")
        changed[i] = (first, last)
        evidence.append(dict(frame=i, removed=q["kongReview"]["removed"]))
        lines[i] = (
            json.dumps(q, separators=(",", ":"), allow_nan=False).encode() + b"\n"
        )
    return b"".join(lines), dict(counts), changed, evidence


def book(data):
    return json.loads(
        subprocess.check_output(
            ["node", HOME / "public_stream.cjs", "source"], input=data
        )
    )["source"]


def record_delta(original, revised):
    """Distinguish a different pause explanation from actually unblocking a turn."""
    counts = Counter()
    for a, b in zip(original["records"], revised["records"], strict=True):
        if (a["segment"], a["frame"]) != (b["segment"], b["frame"]):
            raise ValueError("逐帧牌谱错位")
        for rule in ("cs", "sc"):
            x, y = a[rule], b[rule]
            if x == y:
                continue
            if any(x[k] != y[k] for k in ("rivers", "melds")):
                counts[rule + "_public_changed"] += 1
            if bool(x["blocked"]) != bool(y["blocked"]):
                counts[rule + ("_new_pause" if y["blocked"] else "_released")] += 1
            elif x["blocked"] != y["blocked"]:
                counts[rule + "_new_reason"] += 1
    return dict(counts)


def trial(work):
    name, g, item, root, reference = work
    cv2.setNumThreads(1)
    if name == "opened":
        job = root / g["batch"] / g["clip"]
        data = gzip.decompress(
            (root / "sealed" / g["clip"] / "candidate.tracks.gz").read_bytes()
        )
        branch = "candidate"
    else:
        signals, job = tracks(g, item)
        data = observations(signals, ENABLED)[0]
        branch = "source"
    after, counts, changes, proof = project(data)
    original = book(data)
    revised = book(after) if changes else original
    scored = score(job, dict(source=revised))
    if scored["wall"] != g["wall"] or scored["seed"] != g["seed"]:
        raise ValueError("观测归属错位")
    if not changes and after != data:
        raise ValueError("无改动的观测内容发生变化")
    if name == "opened":
        with gzip.open(root / "sealed" / g["clip"] / "candidate.json.gz") as f:
            if original != json.load(f):
                raise ValueError("未复现原封存结果")
    valid = unchanged = 0
    for t, u in zip(scored["turns"], reference["turns"], strict=True):
        if t["frame"] != u["frame"] or t["actual"] != u["actual"]:
            raise ValueError("弃牌分母错位")
        valid += int(t["source"]["ok"])
        unchanged += int(t["source"] == u[branch])
    stats = changed_positions(job, g["viewer"], changes)
    result = dict(
        dataset=name,
        group=g["group"],
        seed=g["seed"],
        wall=g["wall"],
        counts=counts,
        positions=stats,
        plays=len(scored["turns"]),
        valid=valid,
        same_turns=unchanged,
        same_plays=original["plays"] == revised["plays"],
        same_records=original["records"] == revised["records"],
        record_delta=record_delta(original, revised) if changes else {},
        unsafe=sum(t["source"]["unsafe"] for t in scored["turns"]),
        wrong=sum(t["source"]["wrong"] for t in scored["turns"])
        + scored["source"]["wrong_extra"],
        stale=len(revised["changed"]),
        unverified=verify_transfers(
            read(job / "plan.json")["events"], g["viewer"], revised
        ),
        evidence=proof,
    )
    return result


def run(root, workers):
    # The public development archives and the newly opened group remain separate.
    if verify(root) != read(root / "predictions.json"):
        raise ValueError("须先封存并开分")
    with gzip.open(ARCHIVE / "holdout" / "games.json.gz") as f:
        scored = json.load(f)
    if scored != read(root / "scored-games.json"):
        raise ValueError("开分结果发生变化")
    work = [("opened", g, None, root, g) for g in scored]
    for name in ("recent", "history"):
        with gzip.open(ARCHIVE / (name + ".json.gz")) as f:
            refs = {g["wall"]: g for g in json.load(f)}
        work.extend(
            (name, g, item, root, refs[g["wall"]])
            for g, item in checked_inputs(name == "history")
        )
    if len(work) != 170 or len({item[1]["wall"] for item in work}) != len(work):
        raise ValueError("牌墙遗漏或重复")
    games = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, g in enumerate(pool.map(trial, work), 1):
            games.append(g)
            if i % 10 == 0 or g["evidence"]:
                print(
                    i,
                    g["seed"],
                    g["counts"],
                    g["positions"],
                    g["same_turns"],
                    g["plays"],
                    g["same_plays"],
                    g["same_records"],
                    flush=True,
                )
    if verify(root) != read(root / "predictions.json"):
        raise ValueError("原始封存收据改变")
    report = dict(
        post_score=True,
        enabled_in_v21=False,
        files={
            str(p.name): digest(p) for p in (Path(__file__), HOME / "kong_recheck.py")
        },
        groups={},
    )
    for name in ("recent", "history", "opened"):
        for group in ("regular", "stress"):
            cohort = [g for g in games if (g["dataset"], g["group"]) == (name, group)]
            results = Counter()
            records = Counter()
            positions = Counter()
            for g in cohort:
                results.update(g["counts"])
                results.update(
                    {
                        k: g[k]
                        for k in (
                            "plays",
                            "valid",
                            "same_turns",
                            "unsafe",
                            "wrong",
                            "stale",
                        )
                    }
                )
                results.update(
                    games=1,
                    unverified=len(g["unverified"]),
                    different_plays=int(not g["same_plays"]),
                    different_records=int(not g["same_records"]),
                )
                positions.update(g["positions"])
                records.update(g["record_delta"])
            report["groups"][name + "-" + group] = dict(
                results,
                positions=dict(positions),
                record_delta=dict(records),
                changed_games=[g["seed"] for g in cohort if g["evidence"]],
            )
    target = ARCHIVE / "post-score"
    target.mkdir(exist_ok=True)
    packed(target / "kong-games.json.gz", games)
    report["details"] = digest(target / "kong-games.json.gz")
    saved(target / "kong.json", report)
    print(json.dumps(report["groups"], ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    run(args.root, args.workers)
