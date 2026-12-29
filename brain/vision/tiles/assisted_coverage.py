"""Scripted, post-score reviewer actions, measured apart from automatic results."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
import json
from pathlib import Path
import subprocess

from public_audit import HOME, ROOT, checked_inputs, tracks, observations, paired, read
from resume_score import score, totals

FIXTURES = ROOT / "brain/evidence/vision-public/review-fixtures.json"


def effect(original, current, attempts):
    result = paired(original, current)
    if not attempts and original != current:
        raise ValueError("没有人工尝试却改变了自动比较")
    net = sum(current.values()) - sum(original.values())
    return dict(
        result,
        valid=sum(current.values()),
        plays=len(current),
        attempts=attempts,
        per_attempt=net / attempts if attempts else None,
    )


def review(item, modes, facts):
    import cv2

    cv2.setNumThreads(1)
    saved, archive = item
    raw, job = tracks(saved, archive)
    if modes:
        raw = observations(raw, modes)[0]
    # Only the recorded rule and player's lack suit are supplied as normal setup.
    plan = read(job / "plan.json")
    lack = next(
        (
            e["code"]
            for e in plan["events"]
            if e["action"] == "LACK" and e["seat"] == saved["viewer"]
        ),
        "",
    )
    actions = facts.get(str(saved["seed"]), {})
    output = json.loads(
        subprocess.check_output(
            [
                "node",
                HOME / "assisted_stream.cjs",
                saved["rule"] + "-v1",
                lack,
                json.dumps(actions),
            ],
            input=raw,
        )
    )
    g = score(job, output)
    g["group"] = saved["group"]
    for key, value in output.items():
        g[key]["attempts"] = value.get("attempts", [])
        g[key]["edits"] = value.get("edits", 0)
    return g


def summarize(games):
    def byhand(name):
        return {
            (g["seed"], t["frame"]): t[name]["ok"] for g in games for t in g["turns"]
        }

    original = byhand("auto")
    summary = {}
    for key in ("auto", "time1", "time2", "impact1", "impact2"):
        efforts = sum(len(g[key]["attempts"]) for g in games)
        edits = sum(g[key]["edits"] for g in games)
        assert all(
            g[key]["edits"]
            <= len(g[key]["attempts"])
            <= (0 if key == "auto" else int(key[-1]))
            for g in games
        )
        summary[key] = {
            **totals(games, key),
            **effect(original, byhand(key), efforts),
            "edits": edits,
        }
    return summary


def run(out, audit):
    auto = read(audit / "summary.json")
    with gzip.open(audit / "games.json.gz") as stream:
        frozen = {g["wall"]: g for g in json.load(stream)}
    facts = read(FIXTURES)
    inputs = checked_inputs(auto["history"])
    games = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        replay = partial(review, modes=auto["modes"], facts=facts)
        for g in pool.map(replay, inputs):
            games.append(g)
            if len(games) % 10 == 0:
                print("reviewed", len(games), "/", len(inputs), flush=True)
    for g in games:
        expected = frozen[g["wall"]]
        for a, b in zip(g["turns"], expected["turns"], strict=True):
            assert a["frame"] == b["frame"] and a["auto"] == b["source"], (
                g["seed"],
                a["frame"],
            )
    summary = {
        group: summarize([g for g in games if g["group"] == group])
        for group in ("regular", "stress")
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "games.json.gz").write_bytes(
        gzip.compress(
            json.dumps(games, ensure_ascii=False, separators=(",", ":")).encode(),
            mtime=0,
        )
    )
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    for k, r in summary["regular"].items():
        print(
            k,
            r["valid"],
            r["plays"],
            r["attempts"],
            r["edits"],
            r["wrong"],
            r["unsafe"],
            r["added"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("audit", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.out, args.audit)
