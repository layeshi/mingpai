"""Replay DEV_CS, without rendering. Run with python -B -m brain.vision.companion.baseline."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import resource
import sys
import time

import cv2

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "brain.vision.companion"

from brain.vision.tiles import lesson, public_rules
from .manifest import ROOT, event_audit, load_manifest, require_unlocked, v23_trials
from .metrics import CompanionGamePrediction, aggregate_scores, extract_game_truth, legal_calls, score_game

OUT = ROOT / "build/companion/c1-baseline"
ARMS = ("v21_strict", "v21_unpaused", "v23_strict", "v23_unpaused")


def _rss(who):
    return resource.getrusage(who).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)


def _best(view, cache):
    verdict = public_rules.validate(**view)
    if verdict.status != "pass":
        return None, verdict.reason
    # Identical inputs can recur on adjacent frames. Cache only past successful B10 calls.
    key = (tuple(sorted(view["hand"])), tuple(map(tuple, view["rivers"])),
           tuple(tuple(map(tuple, groups)) for groups in view["melds"]))
    if key not in cache:
        cache[key] = lesson.compare(view)["best"]
    return cache[key], ""


def _streams(lines, v21, v23):
    """One-pass adapter. No deadline, PLAY, answer, or post-discard book publication as input."""
    streams = {arm: [] for arm in ARMS}
    alerts, raw_discards, latest, cache = [], [], {}, {}
    segment = None
    for f, (line, old, new) in enumerate(zip(lines, v21, v23, strict=True)):
        row = json.loads(line)
        if not f == row["frame"] == old["frame"] == new["frame"]:
            raise ValueError("record alignment")
        discards = [c for c in row["changes"] if c["kind"] == "discard"]
        if row["reset"] or row["segment"] != segment or discards:
            latest.clear()
        segment = row["segment"]
        memory = row["memory"]
        for version, record in (("v21", old), ("v23", new)):
            cs = record["cs"]
            if version == "v21":
                hand = [t["code"] for t in memory["items"] if t["zone"] == "hand"]
                ready = memory["turn"]["state"] == "ready"
                allowed = ready and not cs["blocked"]
            else:
                hand = record["hand"]
                allowed = record["gates"][""]["comparison_allowed"]
            view = dict(rule="cs-v1", missing="", hand=hand, rivers=cs["rivers"], melds=cs["melds"])
            best, invalid = _best(view, cache)
            for mode in ("strict", "unpaused"):
                name = version + "_" + mode
                if best and (allowed or mode == "unpaused"):
                    latest[name] = dict(status="play", discard=best, view=view, decision_frame=f,
                                        source_frame=f, confidence=1.0,
                                        reason="B10" if allowed else "B10 pause bypass")
                # Strict replays retain a ready observation over the throw/pending interval
                # subject to ReplayBook's 3500 ms horizon. New discards reset both modes.
                if mode == "strict" and name in latest and f - latest[name]["source_frame"] > 17:
                    del latest[name]
                streams[name].append(latest.get(name) or dict(
                    status="glimpse_request", view=view, decision_frame=f, source_frame=f,
                    confidence=0.0, reason=invalid or cs["blocked"] or "turn not ready"))
        # V23 unpaused only. The arrival frame, never the track's backdated t_ms.
        for change in discards:
            seat, tile = change.get("seat"), change.get("code")
            if seat in (1, 2, 3) and tile in public_rules.FACES:
                calls = legal_calls(new["hand"], new["cs"]["melds"][0], seat, tile)
                raw_discards.append(dict(frame=f, from_seat=seat, tile=tile, calls=sorted(calls)))
                if calls:
                    alerts.append(dict(frame=f, from_seat=seat, tile=tile, calls=sorted(calls),
                                       confidence=1.0))
    return streams, alerts, raw_discards


def predict(source):
    """Shared frozen V21/V23 inference from anonymous observations and images only."""
    start = time.perf_counter()
    capture = {}
    names = ("v21", v23_trials.BOTH)
    books, _, aliases, *_ = v23_trials.predict(v23_trials.d.pictures(source), names, capture)
    lines = capture["lines"]
    streams, calls, raw = _streams(lines, *(books[aliases[n]]["records"] for n in names))
    elapsed = time.perf_counter() - start
    samples = {k: len(net.ms) for k, net in capture["model"].nets.items()}
    if set(samples) != {v23_trials.STRIP, v23_trials.ACTION}:
        raise ValueError("both V23 models required")
    runtime = dict(elapsed_s=elapsed, frames=len(lines), ms_per_frame=1000*elapsed/len(lines),
                   peak_rss_mb=_rss(resource.RUSAGE_SELF),
                   child_peak_rss_mb=_rss(resource.RUSAGE_CHILDREN), model_samples=samples)
    return streams, calls, raw, runtime


def _miss_evidence(opp, raw):
    """Post-scoring diagnostics only. Never extend the credited call window."""
    lo, hi = opp["landing_frame"] - 1, opp["window_end_frame"]
    near = [r for r in raw if lo <= r["frame"] <= hi + 5]
    same = [r for r in near if (r["from_seat"], r["tile"]) == (opp["from_seat"], opp["tile"])]
    if any(r["frame"] <= hi for r in same):
        return "no valid response on matching discard"
    if same:
        return "matching discard late by %d frame(s)" % (same[0]["frame"] - hi)
    if any(r["tile"] == opp["tile"] and r["frame"] <= hi for r in near):
        return "tile attributed to different seat"
    if any(r["from_seat"] == opp["from_seat"] and r["frame"] <= hi for r in near):
        return "different tile from same seat"
    return "no matching raw discard"


def _evaluate(game):
    require_unlocked(game)
    video, tracks = Path(game["video_path"]), Path(game["tracks_path"])
    receipt = game["observations"]
    if (event_audit.digest(video) != receipt["input_sha256"]
            or event_audit.digest(tracks, compressed=receipt["hash_scope"] == "jsonl")
            != receipt["tracks_sha256"]):
        raise ValueError(f"changed input {game['clip']}")
    streams, alerts, raw, runtime = predict((video, tracks, game["profile"]))
    truth = extract_game_truth(game)
    if runtime["frames"] != truth["frames"]:
        raise ValueError("video/label length mismatch")
    arms = {}
    for name in ARMS:
        # Sampling an immutable streaming prediction is the only use of the deadline.
        pred = CompanionGamePrediction(live_turns=[streams[name][t["deadline_frame"]]
                                                   for t in truth["turns"]],
                                       live_calls=alerts if name == "v23_unpaused" else [])
        arms[name] = dict(prediction=pred, score=score_game(truth, pred))
    calls = arms["v23_unpaused"]["score"]["calls"]
    for row, opp in zip(calls, truth["call_opportunities"], strict=True):
        if row["legal_calls"] and not row["hit"]:
            row["miss_evidence"] = _miss_evidence(opp, raw)
    return dict(truth=truth, runtime=runtime, arms=arms, raw_opponent_discards=raw)


def _summarize(games, workers, elapsed):
    runtimes = [g["runtime"] for g in games]
    frames = sum(r["frames"] for r in runtimes)
    seconds = sum(r["elapsed_s"] for r in runtimes)
    samples = {k: sum(r["model_samples"][k] for r in runtimes)
               for k in (v23_trials.STRIP, v23_trials.ACTION)}
    if not all(samples.values()):
        raise ValueError("missing ONNX inferences")
    runtime = dict(workers=workers, elapsed_s=elapsed, frames=frames, summed_replay_s=seconds,
                   ms_per_frame=1000*seconds/frames, peak_rss_mb=max(r["peak_rss_mb"] for r in runtimes),
                   child_peak_rss_mb=max(r["child_peak_rss_mb"] for r in runtimes),
                   model_samples=samples)
    arms = {name: aggregate_scores(g["arms"][name]["score"] for g in games) for name in ARMS}
    call_misses = Counter(row["miss_evidence"] for g in games
                          for row in g["arms"]["v23_unpaused"]["score"]["calls"]
                          if "miss_evidence" in row)
    for metrics in arms.values():
        if (metrics["all"]["games"], metrics["all"]["total_turns"]) != (36, 107):
            raise ValueError("DEV_CS denominator changed")
    return dict(dataset="DEV_CS", v23_arm=v23_trials.BOTH, opencv=cv2.__version__,
                onnx_sha256={k: v23_trials.vision.metadata(k)["export"]["sha256"] for k in samples},
                b10_sha256=event_audit.digest(lesson.BINARY), runtime=runtime, arms=arms,
                v23_unpaused_call_misses=dict(call_misses))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    start = time.perf_counter()
    dev = load_manifest()["DEV_CS"]
    games = []
    # One fresh worker per game makes ru_maxrss a per-game high-water mark.
    with ProcessPoolExecutor(args.workers, max_tasks_per_child=1) as pool:
        for i, result in enumerate(pool.map(_evaluate, dev), 1):
            games.append(result)
            print(f"{i}/{len(dev)} {result['truth']['clip']} {time.perf_counter()-start:.1f}s", flush=True)
    summary = _summarize(games, args.workers, time.perf_counter()-start)
    report = _report(summary, games)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, obj in (("summary", summary), ("details", games)):
        (OUT / f"{name}.json").write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                                                    allow_nan=False) + "\n", encoding="utf8")
    (OUT / "report.md").write_text(report, encoding="utf8")
    print(report.split("## Cohorts")[0])


def _report(summary, games):
    rt = summary["runtime"]
    lines = [
        "# Changsha Companion C1 · DEV_CS", "",
        "36 games · 107 viewer discards · cached observations and existing video only. "
        "All four arms share one replay. No blind scoring or offline smoothing.", "",
        "| Arm | Legal / total | Coverage | Glimpse | Illegal / plays | Optimal / plays¹ | Optimal / applicable | Zero loss¹ | Mean ukeire loss |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, groups in summary["arms"].items():
        s = groups["all"]
        lines.append(f"| {name} | {s['legal_plays']}/{s['total_turns']} | {s['legal_playable_coverage']:.2%} "
                     f"| {s['glimpse_requests']} | {s['illegal_plays']}/{s['playable_turns']} "
                     f"| {s['optimal_matches']}/{s['playable_b10_turns']} ({s['conditional_optimal_rate']:.2%}) "
                     f"| {s['optimal_matches']}/{s['b10_applicable_turns']} ({s['unconditional_optimal_rate']:.2%}) "
                     f"| {s['zero_shanten_loss_count']}/{s['playable_b10_turns']} | {s['mean_ukeire_loss']:.3f} |")
    lines += ["", "¹ All B10-applicable plays count in conditional rates, including illegal attempts. "
              "The JSON also gives legal-only rates. Ukeire loss is the positive part of the B10 best "
              "draw count minus the chosen draw count, over legal comparable plays.", "",
              "## Cohorts and reconstruction", "",
              "| Arm | Slice | Games | Turns | Legal | Illegal | Glimpse | Optimal | Hand exact | Board exact | Public F1 | Persistence | Healed next | Calls hit/positive | FP/negative | Spurious |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, groups in summary["arms"].items():
        for key, s in groups.items():
            lines.append(f"| {name} | {key} | {s['games']} | {s['total_turns']} | {s['legal_plays']} "
                         f"| {s['illegal_plays']} | {s['glimpse_requests']} | {s['optimal_matches']} "
                         f"| {s['hand_exact_rate']:.2%} | {s['board_exact_rate']:.2%} | {s['mean_public_f1']:.3f} "
                         f"| {s['mean_persistence_turns']:.2f} | {s['healed_next_turn_rate']:.2%} "
                         f"| {s['call_hits']}/{s['positive_opps']} | {s['call_fp_on_negative']}/{s['negative_opps']} "
                         f"| {s['spurious_calls']} |")
    lines += ["", "Each erroneous turn starts its own persistence count including that turn. "
              "Only errors with a following turn in the same game enter the healing rate. "
              "Rates with a zero denominator use zero. Public F1 counts copies by zone, seat and tile.", "",
              "## Live call audit", "",
              "Only v23_unpaused issues alerts. Other arms are silent controls. A raw opponent discard "
              "triggers the Legacy rules on the current estimated hand and own melds. This naive detector "
              "assumes wall availability and an unlocked viewer. Alerts use arrival time. The window "
              "opens one frame before ceil(5 × landing time) and closes on the last frame before the next "
              "action starts. The first valid hit determines latency. Wrong seat, tile or timing is spurious.", "",
              "| Arm | Hits | Recall | Exact set | FP on negatives | FP rate | Spurious | Mean latency (frames) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, groups in summary["arms"].items():
        s = groups["all"]
        lag = s["mean_call_latency_frames"]
        latency = "—" if lag is None else f"{lag:.2f}"
        lines.append(f"| {name} | {s['call_hits']}/{s['positive_opps']} | {s['call_recall']:.2%} "
                     f"| {s['call_exact_hits']}/{s['positive_opps']} | {s['call_fp_on_negative']}/{s['negative_opps']} "
                     f"| {s['call_fp_rate']:.2%} | {s['spurious_calls']} | {latency} |")
    lines += ["", "V23 unpaused hits by legal action (opportunities can overlap)", ""]
    for action, stats in summary["arms"]["v23_unpaused"]["all"]["call_by_type"].items():
        lines.append(f"- {action} {stats['hits']}/{stats['opportunities']}")
    lines += ["", "### V23 unpaused missed opportunities and false alerts", "",
              "Late detections within five frames after close are shown for diagnosis only. "
              "A spurious alert can also coincide with a missed opportunity.", "",
              "| Clip | Frames | Seat | Tile | Calls | Viewer took | Evidence |",
              "|---|---:|---:|---|---|---|---|"]
    for game in games:
        truth = game["truth"]
        score = game["arms"]["v23_unpaused"]["score"]
        for row, opp in zip(score["calls"], truth["call_opportunities"], strict=True):
            if "miss_evidence" in row or row["fp"]:
                lines.append(f"| {truth['clip']} | {opp['landing_frame']-1}–{opp['window_end_frame']} "
                             f"| {opp['from_seat']} | {opp['tile']} | {', '.join(opp['legal_calls']) or 'none'} "
                             f"| {opp['actual_viewer_action'] or '—'} | {row.get('miss_evidence', 'false positive')} |")
        for alert in score["spurious_alerts"]:
            lines.append(f"| {truth['clip']} | {alert['frame']} | {alert['from_seat']} "
                         f"| {alert['tile']} | {', '.join(alert['calls'])} | — | spurious alert |")
    lines += ["", "## Illegal play audit", ""]
    misses, illegal = [], []
    for name in ARMS:
        for game in games:
            truth, arm = game["truth"], game["arms"][name]
            for row, p, t in zip(arm["score"]["turns"], arm["prediction"]["live_turns"], truth["turns"], strict=True):
                if not row["root_cause"]:
                    continue
                label = f"{name} | {truth['cohort']} {truth['group']} | {truth['clip']} | {row['deadline_frame']}"
                if row["playable"] and not row["legal"]:
                    illegal.append(f"- {label} | suggested {row['discard']} | actual hand {' '.join(t['gt_view']['hand'])}")
                evidence = [f"{t['previous_action']} {t['previous_code']}"]
                if row["missing_tiles"]:
                    evidence.append("missing " + " ".join(row["missing_tiles"]))
                if row["extra_tiles"]:
                    evidence.append("extra " + " ".join(row["extra_tiles"]))
                for group in row["missing_own_melds"]:
                    evidence.append("missing meld " + " ".join(group))
                misses.append(f"| {label} | {p['source_frame']} | {row['discard'] or 'glimpse'} "
                              f"| {row['best'] or '—'} | {', '.join(row['causes'])} "
                              f"| {', '.join(evidence)} | {p['reason']} |")
    lines.extend(illegal or ["No illegal recommendations in any arm."])
    lines += ["", "## Missed and suboptimal turns", "",
              "Primary categories use observable discrepancies in this order — self kong, hand, melds, rivers, "
              "then a missed decision on an exact board (including a teaching pause). Excess hand tiles "
              "fully accounted for by a missing viewer meld count as a meld error. Additional discrepancies "
              "follow the primary category. These are diagnostic labels, not proof of a model-level cause.", ""]
    for name, groups in summary["arms"].items():
        counts = groups["all"]["root_causes"]
        lines.append(f"- {name} — " + ", ".join(f"{k} {n}" for k, n in sorted(counts.items(), key=lambda x: -x[1])))
    lines += ["", "| Arm | Slice | Clip | Deadline | Source | Suggestion | GT B10 | Causes | Physical evidence | Reason |",
              "|---|---|---|---:|---:|---|---|---|---|---|", *misses, "",
              "## Method and resource use", "",
              "The adapter samples a stream at the known viewer deadlines. It measures decision availability "
              "at these instants, not autonomous turn timing. It never uses post-discard teaching publications. "
              "V21 strict requires a ready turn with an unblocked Changsha replay. V23 strict uses the frozen "
              "comparison_allowed gate. Strict suggestions expire after 3.5 seconds. Unpaused retains the latest "
              "B10-valid view even with warnings. A new observed discard or segment clears both modes. "
              "Confidence is a binary availability flag. Only predictions formed by the deadline are scored.", "",
              f"V23 uses {summary['v23_arm']} on OpenCV {summary['opencv']}. "
              f"Model evaluations — strip {rt['model_samples']['strip_v23']}, action {rt['model_samples']['action_v23']}.", "",
              f"{rt['workers']} workers, {rt['frames']} frames, {rt['elapsed_s']:.2f} s wall time through scoring. "
              f"Summed paired replay time {rt['summed_replay_s']:.2f} s ({rt['ms_per_frame']:.2f} ms/frame), "
              "excluding input verification and grading. "
              f"Peak Python worker RSS {rt['peak_rss_mb']:.1f} MiB, child high-water mark "
              f"{rt['child_peak_rss_mb']:.1f} MiB. Separate process peaks do not measure simultaneous total RSS.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
