"""Run previously scored Changsha clips as regressions. Never write into C4 or C5."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from math import ceil
from pathlib import Path

import cv2

from brain.vision.companion import eval_runner, manifest, metrics
from brain.vision.companion.engine import CompanionEngine, smooth_offline
from . import source
from .presenter import Presenter


def predict(path, output, threads):
    cv2.setNumThreads(threads)
    engine = CompanionEngine()
    rows = [row for row, _ in source.observations(path, engine)]
    data = dict(video_sha256=source.digest(path), rows=rows,
                live_turns=[t["live"] for t in engine.trace.values()],
                live_calls=engine.live_calls, autonomous_turns=engine.autonomous_turns,
                offline_turns=smooth_offline(engine), heals=engine.hand.heals,
                peak_mb=eval_runner._rss())
    with gzip.open(output, "xt") as f:
        json.dump(data, f, allow_nan=False)
    print(path.parent.name, len(rows), "frames", round(sum(r["ms"] for r in rows)/1000, 2),
          "s", flush=True)


def cohorts():
    # Only the already published C5 roster may be used as a regression set.
    from brain.vision.companion import blind_eval

    old, _ = blind_eval.unseal()
    frozen = json.loads((blind_eval.CACHE / "freeze.json").read_bytes())
    games = manifest.load_manifest(include_blind_paths=True)
    regression = games["BLIND_CS"]
    if set(old) != {g["clip"] for g in regression} or any(
        source.digest(Path(g["video_path"])) != frozen["video_sha256"][g["clip"]]
        for g in regression
    ):
        raise ValueError("expected the previously scored C5 videos")
    return {
        "regression": regression,
        "dev": games["DEV_CS"],
        "train_longest": [g for g in games["TRAIN_CAL_CS"] if len(g["turns"]) >= 5],
    }


def audit(game, data):
    """Only called after inference completes. Score the actual presenter, including expiry."""
    from brain.vision.companion import blind_eval

    video = Path(game["video_path"])
    if data["video_sha256"] != source.digest(video):
        raise ValueError("prediction and video differ")
    presenter = Presenter()
    rows = [presenter.step(r) for r in data["rows"]]
    path = video.with_name("events.json")
    labels = json.loads(path.read_bytes())
    if len(rows) != labels["video"]["frames"] or any(
        len(data[key]) != len(rows) for key in ("live_turns", "offline_turns")
    ):
        raise ValueError("incomplete prediction")
    if game["locked"]:
        truth, _ = blind_eval.truth(game, data)
    else:
        truth = metrics.extract_game_truth(game)
    deadlines = [t["deadline_frame"] for t in truth["turns"]]
    sample = {k: [data[k][f] for f in deadlines] for k in ("live_turns", "offline_turns")}
    cues = [r["tip"] for r in rows if r["tip"] and r["tip"]["start"] == r["i"]]
    plays = [c for c in cues if c["kind"] == "play"]
    alerts = [data["rows"][c["start"]]["call"] for c in cues if c["kind"] == "call"]
    score = metrics.score_game(truth, dict(sample, live_calls=alerts))
    viewer, actions = labels["config"]["seat"], labels["events"]
    physical = metrics._labels(
        Path(game.get("frames_path", video.with_name("frames.jsonl"))),
        {p["start"] for p in plays}, len(rows),
    )
    absent = [p for p in plays
              if (viewer, "hand", p["tile"]) not in physical[p["start"]].values()]
    own = [i for i, e in enumerate(actions) if e["seat"] == viewer and e["action"] == "PLAY"]
    for row, i in zip(score["turns"], own, strict=True):
        start = ceil(actions[i-1]["time"] * source.FPS)
        landing = ceil(actions[i]["end"] * source.FPS)
        tip = next((p for p in plays if start <= p["start"] <= row["deadline_frame"]), None)
        if tip:
            plays.remove(tip)
        row.update(first=tip, first_optimal=bool(tip and tip["tile"] == row["best"]),
                   landing=landing, residual=(rows[landing]["tip"] or {}).get("kind") == "play")
    upgrades = [dict(frame=r["i"], **e) for r in rows for e in r["events"] if e["kind"] == "upgrade"]
    return dict(clip=game["clip"], video_sha256=data["video_sha256"],
                score=score, extra_plays=plays, absent_at_onset=absent, upgrades=upgrades,
                look=[c["start"] for c in cues if c["kind"] == "look"], heals=data["heals"],
                frames=len(rows), peak_mb=data["peak_mb"])


def summarize(results):
    scores = [r["score"] for r in results]
    turns = [t for s in scores for t in s["turns"]]
    return dict(metrics.aggregate_scores(scores)["all"],
                frames=sum(r["frames"] for r in results),
                first=sum(bool(t["first"]) for t in turns),
                first_optimal=sum(t["first_optimal"] for t in turns),
                extra_plays=sum(len(r["extra_plays"]) for r in results),
                absent_at_onset=sum(len(r["absent_at_onset"]) for r in results),
                residual=sum(t["residual"] for t in turns),
                looks=sum(len(r["look"]) for r in results),
                heals=sum(len(r["heals"]) for r in results),
                peak_worker_mb=max(r["peak_mb"] for r in results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--set", choices=("regression", "dev", "train_longest"), default="regression")
    parser.add_argument("--clip", action="append")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    games = [g for g in cohorts()[args.set] if not args.clip or g["clip"] in args.clip]
    if not games or args.clip and len(games) != len(args.clip):
        parser.error("unknown or duplicate clip in cohort")
    args.out.mkdir(exist_ok=True, parents=True)
    paths = [args.out / (g["clip"] + ".json.gz") for g in games]
    if not args.score_only:
        if any(p.exists() for p in paths):
            parser.error("use a fresh output directory or --score-only")
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = [pool.submit(predict, Path(g["video_path"]), p, args.threads)
                    for g, p in zip(games, paths, strict=True)]
            for job in jobs:
                job.result()
    results = []
    for game, path in zip(games, paths, strict=True):
        with gzip.open(path, "rt") as f:
            results.append(audit(game, json.load(f)))
    summary = summarize(results)
    report = dict(cohort=args.set, summary=summary, results=results)
    print(json.dumps(summary, indent=2))
    (args.out / (args.set + ".json")).write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
