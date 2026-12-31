"""Inspect an already scored group. No training or prediction entry point."""
from collections import Counter
import itertools
import json
from statistics import mean

from .studio import HOME, check, read, seal, sha
from . import results, trial


def deviations(turn):
    out = {}
    for zone in ("hand", "rivers", "melds"):
        def flatten(cards):
            if zone == "hand":
                return Counter(cards)
            return Counter(f"{s}/" + (" ".join(sorted(c)) if zone == "melds" else c)
                           for s, side in enumerate(cards) for c in side)
        expected, seen = (flatten(turn[key][zone]) for key in ("expected", "observed"))
        if expected != seen:
            out[zone] = dict(missing=dict(expected-seen), extra=dict(seen-expected))
    check(turn["exact"] == (not out), "unexpected score mismatch")
    return out


def audit():
    folder = HOME/"runs/blind"
    check((folder/"report.json").exists(), "scored batch required")
    report = read(folder/"report.json")
    info = results.collect("blind")
    check(info == read(HOME/"summaries/blind.json"), "saved scores differ")
    games, lengths, errors, extras, disagreements = [], [], [], [], []
    for score, diag in zip(report["games"], info["games"], strict=True):
        name, turns = diag["name"], score["turns"]
        runs = []
        for correct, items in itertools.groupby(enumerate(turns, 1), key=lambda pair: pair[1]["exact"]):
            group = list(items)
            if not correct:
                runs.append([group[0][0],group[-1][0]])
                lengths.append(len(group))
        for j,t in enumerate(turns, 1):
            diff = deviations(t)
            if diff:
                errors.append(dict(game=name, turn=j, deadline=t["frame"], changes=diff,
                                   hint=t["first"]["tile"] if t["first"] else None, best=t["best"],
                                   next_exact=turns[j]["exact"] if j<len(turns) else None))
            if t["first"] and not t["first_correct"]:
                disagreements.append(dict(game=name, turn=j, first=t["first"], best=t["best"],
                                          quality=results.first_quality(t)))
        for cue in score["extra_calls"]:
            # Independently match by time only to catch spurious cues on a
            # misread discard. Keep the original seat and face metric intact.
            overlap = [w for w in score["calls"] if w["landing_frame"]-1 <= cue["frame"] <= w["window_end_frame"]]
            extras.append(dict(game=name, cue=cue, time_overlap=overlap))
        games.append(dict(name=name, errors=runs,
                          missed=[dict(turn=j,frame=t["frame"],look=t["look"])
                                  for j,t in enumerate(turns,1) if not t["first"]],
                          missed_calls=[c for c in score["calls"] if c["legal_calls"] and not c["hit"]]))
    q = info["quality"]
    check(sum(lengths) == q["turns"]-q["exact"] == len(errors)
          and max(lengths,default=0) == q["max_consecutive_errors"]
          and sum(e["next_exact"] is True for e in errors)==q["exact_next_turn"], "streak mismatch")
    lost = [dict(name=g["name"], **r) for g in info["games"] for r in g["recovery"] if not r["target_seen"]]
    return dict(report=sha(folder/"report.json"), games=games, streak_lengths=lengths,
                mean_streak=mean(lengths) if lengths else None,
                mean_persistence_turns=sum(n*(n+1)//2 for n in lengths)/len(errors) if errors else None,
                total_hidden_draws_before_play=len(lost), hidden_draws=lost,
                errors=errors, disagreements=disagreements, extra_calls=extras)


if __name__ == "__main__":
    data = audit()
    path = HOME/"summaries/blind-errors.json"
    if not path.exists():
        seal(path, data)
    check(read(path)==data, "prior postmortem changed")
    print(json.dumps({k:data[k] for k in ("streak_lengths","mean_streak","mean_persistence_turns",
                                          "total_hidden_draws_before_play","disagreements")},indent=2))
