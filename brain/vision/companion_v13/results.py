"""Summarize sealed predictions. Never start a trial or change an existing score."""
import argparse
import gzip
import json

import numpy as np

from . import diagnostics, scoring, trial
from .studio import HOME, check, read, seal, sha


def timing(samples):
    ms = np.asarray(samples, dtype=float)
    check(ms.size and np.isfinite(ms).all() and (ms >= 0).all(), "invalid frame times")
    return dict(n=len(ms), mean_ms=round(float(ms.mean()), 2),
                p95_ms=round(float(np.percentile(ms, 95)), 2), max_ms=round(float(ms.max()), 2),
                over_200=int((ms > 200).sum()))


def first_quality(turn):
    """Score the very first emitted discard, even if it changes before the deadline."""
    first, best = turn["first"], turn["best"]
    if not first or not best or turn["illegal"]:
        return None
    choices = scoring.metrics.lesson.compare(turn["expected"])
    check(best == choices["best"], "reference B10 has changed")
    options = {item["code"]:item for item in choices["choices"]}
    pick, optimum = options[first["tile"]], options[best]
    return dict(shanten_delta=pick["distance"]-optimum["distance"],
                ukeire_loss=max(0, sum(optimum["draws"].values())-sum(pick["draws"].values())))


def ratio(n, total):
    return round(n/total, 5) if total else None


def quality(games):
    summary = scoring.summarize(games)
    turns = [t for g in games for t in g["turns"]]
    rated = [t for t in turns if t["best"] and t["first"]]
    choices = [q for t in rated if (q := first_quality(t))]
    correct = sum(t["first_correct"] and not t["illegal"] for t in rated)
    zero = sum(q["shanten_delta"] <= 0 for q in choices)
    calls = [c for g in games for c in g["calls"]]
    # An alert that mixes allowed and disallowed actions is still a partial hit.
    # Report every invented action as well as false positives on negative windows.
    wrong = sum(len(set(a["calls"]) - set(c["legal_calls"])) for c in calls for a in c["alerts"])
    extra = {}
    if games and all("supplements" in g for g in games):
        options = [w for g in games for w in g["supplements"]["windows"]]
        extra["own_supplements"] = dict(
            draws=sum(g["supplements"]["draws"] for g in games),
            eligible=sum(w["eligible"] for w in options), hits=sum(w["hit"] for w in options),
            invalid=sum(w["invalid"] for w in options),
            outside=sum(len(g["supplements"]["outside"]) for g in games))
    return dict(**summary, **extra, hand=sum(t["hand"] for t in turns), river=sum(t["river"] for t in turns),
                meld=sum(t["meld"] for t in turns), look_turns=sum(t["look"] for t in turns),
                look_total=sum(len(g["looks"]) for g in games),
                legal_coverage=ratio(summary["first"]-summary["illegal"], len(turns)),
                emitted_comparable=len(rated), legal_comparable=len(choices),
                b10_conditional=ratio(correct,len(rated)), b10_all_comparable=ratio(correct,summary["b10_comparable"]),
                b10_all_turns=ratio(correct,len(turns)), no_shanten_loss=zero,
                no_shanten_loss_rate=ratio(zero,len(rated)),
                mean_ukeire_loss=ratio(sum(q["ukeire_loss"] for q in choices),len(choices)),
                action_recall=ratio(summary["hits"],summary["opportunities"]),
                set_recall=ratio(summary["exact_calls"],summary["opportunities"]),
                wrong_actions_in_windows=wrong,
                false_rate=ratio(summary["false_calls"],summary["negatives"]))


def collect(stage, names=None):
    folder = HOME/"runs"/stage
    blind = stage == "blind"
    check(not (blind and names), "cannot select blind games")
    rows = trial.roster(blind)
    frozen = read(folder/"freeze.json")
    stamp = trial.snapshot(folder, blind, frozen.get("backend","opencv"))
    report = None
    if not names:
        check((folder/"report.json").is_file(), "wait for the complete trial report")
        report = read(folder/"report.json")
        batch = trial.verify_batch(folder, rows, stamp)
        check(report["sealed"] == batch and report["freeze"] == stamp
              and [g["clip"] for g in report["games"]] == [r["clip"] for r in rows]
              and report["summary"] == scoring.summarize(report["games"]), "invalid trial report")
    else:
        check(set(names) <= {r["name"] for r in rows} and len(set(names)) == len(names), "unknown/duplicate clip")
    scores, games, times = [], [], []
    for index, row in enumerate(rows):
        name = row["name"]
        if names and name not in names:
            continue
        path = folder/f"prediction-{index:02}.json.gz"
        marker = read(folder/f"seal-{index:02}.json")
        check(marker == dict(clip=row["clip"], freeze=stamp, prediction=sha(path)), "wrong prediction")
        if report:
            score = report["games"][index]
        else:
            score = read(folder/(name+".json"))
            check(score == trial.grade(folder, row, index), "development score has changed")
        job, receipt = trial.receipt(row)
        check(score["clip"] == row["clip"] and len(score["turns"]) == row["turns"], "wrong game")
        check(sha(job/"frames.jsonl") == receipt["outputs"]["frames.jsonl"]
              and all(sha(job/k) == digest for k,digest in row["meta"].items()), "diagnostic labels changed")
        with gzip.open(path) as stream:
            data = json.load(stream)
        check(data["video_sha256"] == receipt["outputs"]["video.mp4"]
              and len(data["rows"]) == score["frames"] == row["frames"], "wrong recording")
        info = diagnostics.analyze(job, data, score)
        ms = [r["ms"] for r in data["rows"]]
        times.extend(ms)
        scores.append(score)
        games.append(dict(name=name, clip=row["clip"], prediction=marker["prediction"],
                          video=receipt["outputs"]["video.mp4"], quality=quality([score]), timing=timing(ms),
                          peak_mib=round(info["peak_mb"],2), recovery=info["recovery"], groups=info["groups"],
                          repairs=[[r["i"],r["recovered"]] for r in data["rows"] if r.get("recovered")],
                          looks=score["looks"], extra_calls=score["extra_calls"], extra_plays=score["extra_plays"],
                          **({"supplements":score["supplements"]} if "supplements" in score else {}),
                          **({"draw_visibility":info["draw_visibility"]} if info["draw_visibility"] else {}),
                          calls=[c for c in score["calls"] if c["legal_calls"] or c["alerts"]],
                          turns=[{k:v for k,v in t.items() if k not in ("observed","expected","legal")}
                                 for t in score["turns"]]))
    return dict(stage=stage, freeze=stamp, selection=trial.SELECTION,
                report=sha(folder/"report.json") if report else None,
                quality=quality(scores), timing=timing(times), peak_mib=max(g["peak_mib"] for g in games),
                games=games)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["baseline","coreml-control","grip-test","recovery-test","finder-test","kong-check","candidate","blind"])
    cli.add_argument("--clip", action="append")
    cli.add_argument("--save", action="store_true")
    args = cli.parse_args()
    out = collect(args.stage, args.clip)
    if args.save:
        name = args.stage + "".join("-"+key for key in args.clip or []) + ".json"
        path = HOME/"summaries"/name
        if not path.exists():
            seal(path, out)
        check(read(path) == out, "saved summary differs")
    print(json.dumps({key:val for key,val in out.items() if key != "games"}, indent=2))
