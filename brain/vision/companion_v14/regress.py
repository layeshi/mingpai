"""Paired, sealed cs-v1 replays. Run with python -B -m brain.vision.companion_v14.regress."""
import argparse
import csv
from dataclasses import dataclass
import gzip
import inspect
import json
import multiprocessing
from pathlib import Path
import resource
import sys

import cv2
import numpy as np

from brain.vision.companion.long_game import LongGameEngine
from brain.vision.companion_v13 import benchmark, scoring, studio, trial
from brain.vision.companion_v13.studio import check, read, seal, sha
from brain.vision.companion_viewer import regression, source
from brain.vision.companion_viewer.presenter import Presenter

OUT = source.HOME / "v14" / "regress"
SETS = ("dev", "c5", "special", "long")
BACKEND = "coreml-kongs"
VERSIONS = ("v1.3", "v1.4")


@dataclass(frozen=True)
class Clip:
    cohort: str
    name: str
    video: Path
    digest: str
    row: dict | None = None


def clips(sets):
    """Read only rosters, receipts and input video bytes before prediction."""
    if "dev" in sets:
        for key in ("table", "cover", "response", "motion"):
            path = source.video(key)
            yield Clip("dev", key, path, sha(path))
    if "c5" in sets:
        # cohorts() also loads historical results. Verify against it only
        # after sealing, taking the input list from the C5 video receipt.
        freeze = read(source.HOME / "c5-blind" / "freeze.json")
        rows = freeze["BLIND_CS"]
        check(len(rows) == 10 and len({r["clip"] for r in rows}) == 10, "wrong C5 roster")
        for row in rows:
            key = row["clip"]
            path = source.BUILD / "v23" / "blind" / row["group"] / key / "video.mp4"
            check(row["rule"] == "cs-v1" and sha(path) == freeze["video_sha256"][key],
                  "C5 video changed")
            yield Clip("c5", key, path, freeze["video_sha256"][key])
    for cohort, count, turns in (("special", 5, 48), ("long", 10, 124)):
        if cohort not in sets:
            continue
        rows = trial.roster(cohort == "long")
        check(len(rows) == count and sum(r["turns"] for r in rows) == turns, "v1.3 roster changed")
        for row in rows:
            job, receipt = trial.receipt(row)
            yield Clip(cohort, row["name"], job / "video.mp4", receipt["outputs"]["video.mp4"], row)


def options(version):
    check(version in VERSIONS, "unknown engine")
    config = benchmark.BACKENDS[BACKEND].copy()
    if version == "v1.4":
        config["engine_factory"] = LongGameEngine
    return config


def _worker(video, version, output):
    """One fresh process per measurement. No labels or deadlines passed in."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(studio.HOME / "bench-env"))
    cv2.setNumThreads(2)
    engine, stream = source.live_pipeline(video, **options(version))
    presenter = Presenter()
    rows, presented = [], []
    for row, _ in stream:
        rows.append(row)
        presented.append(presenter.step(row))
    data = dict(version=version, backend=BACKEND, video_sha256=sha(video),
                rows=rows, presented=presented, live_calls=engine.live_calls,
                live_turns=[t["live"] for t in engine.trace.values()], heals=engine.hand.heals,
                peak_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                (2**20 if sys.platform == "darwin" else 1024))
    with gzip.open(output, "xt") as stream:
        json.dump(data, stream, allow_nan=False)
    output.chmod(0o400)


def _load(path, clip, version):
    with gzip.open(path, "rt") as stream:
        data = json.load(stream)
    n = len(data["rows"])
    check(data["version"] == version and data["backend"] == BACKEND
          and data["video_sha256"] == clip.digest and n > 0
          and n == len(data["presented"]) == len(data["live_turns"])
          and (not clip.row or n == clip.row["frames"]), "invalid prediction")
    return data


def predict(video, version, path):
    process = multiprocessing.get_context("spawn").Process(target=_worker, args=(video, version, path))
    process.start()
    process.join()
    check(process.exitcode == 0, f"inference failed for {video.parent.name} {version}")


def _runtime():
    # Never call the v1.3 snapshot writer, even when a receipt is missing.
    path = studio.HOME / "runs" / "candidate" / "freeze.json"
    frozen = read(path)
    check(frozen["backend"] == BACKEND and
          all(sha(studio.ROOT / k) == v for k, v in frozen["files"].items()),
          "runtime differs from the frozen v1.3 candidate")
    return dict(candidate=sha(path), backend=BACKEND, engine=sha(Path(inspect.getfile(LongGameEngine))),
                controller=sha(Path(__file__)), scorer=sha(Path(scoring.__file__)))


def _ratio(n, total):
    return round(n / total, 5) if total else None


def summarize(results):
    """Use the original windows and denominators, resetting error runs per video."""
    games = [g for g, _, _ in results]
    summary = scoring.summarize(games)
    turns = [t for g in games for t in g["turns"]]
    runs = 0
    for g in games:
        previous_error = False
        for turn in g["turns"]:
            runs += int(not turn["exact"] and not previous_error)
            previous_error = not turn["exact"]
    n = len(turns)
    legal = summary["first"] - summary["illegal"]
    rated = sum(bool(t["best"] and t["first"]) for t in turns)
    correct = sum(t["first_correct"] and not t["illegal"] for t in turns)
    ms = np.asarray([x for _, samples, _ in results for x in samples], dtype=float)
    check(ms.size == summary["frames"] and ms.size and np.isfinite(ms).all()
          and (ms >= 0).all(), "invalid timing")
    calls = [c for g in games for c in g["calls"]]
    windows = [w for g in games for w in g["supplements"]["windows"]]
    return dict(**summary, hand=sum(t["hand"] for t in turns),
                river=sum(t["river"] for t in turns), meld=sum(t["meld"] for t in turns),
                legal_first=legal, legal_coverage=_ratio(legal, n), emitted_comparable=rated,
                b10_conditional=_ratio(correct, rated),
                b10_all_comparable=_ratio(correct, summary["b10_comparable"]),
                set_recall=_ratio(summary["exact_calls"], summary["opportunities"]),
                action_recall=_ratio(summary["hits"], summary["opportunities"]),
                false_rate=_ratio(summary["false_calls"], summary["negatives"]),
                wrong_actions_in_windows=sum(len(set(a["calls"]) - set(c["legal_calls"]))
                                             for c in calls for a in c["alerts"]),
                supplement_eligible=sum(w["eligible"] for w in windows),
                supplement_hits=sum(w["hit"] for w in windows),
                supplement_invalid=sum(w["invalid"] for w in windows),
                supplement_outside=sum(len(g["supplements"]["outside"]) for g in games),
                error_runs=runs, mean_error_run=round((n - summary["exact"]) / runs, 5) if runs else 0,
                mean_ms=round(float(ms.mean()), 2), p95_ms=round(float(np.percentile(ms, 95)), 2),
                max_ms=round(float(ms.max()), 2), over_200=int((ms > 200).sum()),
                peak_mib=round(max(peak for _, _, peak in results), 2))


def _score(clip, data):
    job = clip.video.parent
    check(sha(clip.video) == clip.digest, "video changed during replay")
    if clip.row:
        _, receipt = trial.receipt(clip.row)
        check({k: sha(job / k) for k in studio.META} == clip.row["meta"]
              and sha(job / "frames.jsonl") == receipt["outputs"]["frames.jsonl"],
              "v1.3 answers changed")
    game = scoring.audit(job, data)
    if clip.row:
        check(len(game["turns"]) == clip.row["turns"], "turn denominator changed")
    return game, [r["ms"] for r in data["rows"]], data["peak_mb"]


def _output(path):
    out = path.resolve()
    for protected in (studio.HOME, studio.ROOT / "brain" / "evidence",
                      Path(studio.__file__).parent, Path(source.__file__).parent):
        check(not out.is_relative_to(protected.resolve()) and
              not any(p.exists() and p.samefile(protected) for p in (out, *out.parents)),
              "protected input directory")
    check(not out.exists() or (out.is_dir() and not any(out.iterdir())),
          "use an empty output directory")
    return out


def run(out, sets=SETS):
    check(sets and set(sets) <= set(SETS) and len(set(sets)) == len(sets), "invalid sets")
    out = _output(out)
    runtime = _runtime()
    jobs = [(clip, version) for clip in clips(sets) for version in VERSIONS]
    rows = [dict(clip=c.video.parent.name, name=c.name, cohort=c.cohort, version=v, video=c.digest)
            for c, v in jobs]
    check(rows and len({(r["clip"], r["version"]) for r in rows}) == len(rows), "duplicate clip")
    seal(out / "freeze.json", dict(runtime=runtime, roster=rows))
    stamp = sha(out / "freeze.json")
    markers = []
    for i, (clip, version) in enumerate(jobs):
        path = out / f"prediction-{i:02}.json.gz"
        predict(clip.video, version, path)
        _load(path, clip, version)
        marker = dict(clip=rows[i]["clip"], freeze=stamp, prediction=sha(path))
        seal(out / f"seal-{i:02}.json", marker)
        markers.append(marker)
        print("sealed", clip.name, version, flush=True)
    check(runtime == _runtime() and sha(out / "freeze.json") == stamp, "runtime or roster changed")
    seal(out / "sealed.json", markers)
    batch = trial.verify_batch(out, rows, stamp)

    # The entire comparison, including both engines, must be sealed first.
    if "c5" in sets:
        official = {g["clip"]: Path(g["video_path"]) for g in regression.cohorts()["regression"]}
        check(official == {c.name: c.video for c, _ in jobs if c.cohort == "c5"}, "C5 roster drift")
    results, table = {}, []
    for i, (clip, version) in enumerate(jobs):
        path = out / f"prediction-{i:02}.json.gz"
        check(sha(path) == markers[i]["prediction"], "prediction changed")
        result = _score(clip, _load(path, clip, version))
        results.setdefault((clip.cohort, version), []).append(result)
        table.append(dict(cohort=clip.cohort, name=clip.name, clip=rows[i]["clip"],
                          version=version, **summarize([result])))
    check(trial.verify_batch(out, rows, stamp) == batch, "batch changed")
    summary = {s: {v: summarize(results[s, v]) for v in VERSIONS} for s in sets}
    report = dict(freeze=stamp, sealed=batch, summary=summary, games=table)
    with (out / "comparison.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        for row in table:
            writer.writerow(dict(row, by_action=json.dumps(row["by_action"], sort_keys=True)))
    seal(out / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--sets", nargs="+", choices=SETS, default=SETS,
                        help="dev = four viewer clips, c5 = ten, special = five, long = ten")
    args = parser.parse_args()
    print(json.dumps(run(args.out, args.sets)["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
