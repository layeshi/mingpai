"""Post-prediction scoring only. C++ judge for legal actions, physical IDs for onset checks."""
from collections import Counter
import math

from .studio import check, plan, read
from brain.vision.companion import metrics
from brain.vision.companion_viewer.presenter import Presenter


def view(board, viewer):
    def pack(kind, tile):
        if kind == 1:
            return plan.CODES[tile-1:tile+2]
        check(kind in (2, 3), "unsupported judge pack")
        return [plan.CODES[tile]] * (3 if kind == 2 else 4)

    order = [(viewer + j) % 4 for j in range(4)]
    return dict(rule="cs-v1", missing="",
                hand=sorted(plan.CODES[i] for i in board["hands"][viewer]),
                rivers=[[plan.CODES[i] for i in board["rivers"][s]] for s in order],
                melds=[[pack(*p) for p in board["packs"][s]] for s in order])


def call_types(legal):
    kinds = {a.split()[0] for a in legal} - {"PASS"}
    check(kinds <= {"CHI", "PENG", "HU", "OPEN", "BU"}, "unexpected response")
    return sorted({"GANG" if k in ("OPEN", "BU") else k for k in kinds})


def truth(record, labels):
    """Replay each physical discard once. Never ask the visual engine for the legal set."""
    viewer, events = labels["config"]["seat"], labels["events"]
    check(record["version"] == "cs-v1" and record["rule"] == "cs"
          and labels["video"]["format"][-1] == 5, "not a Changsha classic 5 Hz game")
    moves, cards, judge = record["moves"], record["wall"], plan.binary("cs-v1")
    before = plan.judge(judge, "cs", cards, [])
    board = plan.present(None, before)
    plays = [(i, e) for i, e in enumerate(events) if e["action"] == "PLAY"]
    turns, opps, draws = [], [], []
    for j, choices in enumerate(moves):
        if before["phase"] == "DRAW" and before["actor"] == viewer:
            legal = before["players"][viewer]["legal"]
            options = [a for a in legal if a.startswith(("BU ", "OPEN "))]
            pungs = [plan.CODES[t] for kind,t in board["packs"][viewer] if kind == 2]
            draws.append(dict(legal=options, pungs=pungs, action=choices[viewer]))
        after = plan.judge(judge, "cs", cards, moves[:j], choices)
        updated = plan.present(board, after)
        if after["phase"] == "PLAY":
            i, move = plays[len(turns) + len(opps)]
            seat, tile = after["actor"], move["code"]
            check(seat == move["seat"] and f"{seat} PLAY {tile}" in after["events"], "replay drift")
            landing = math.ceil(move["end"]*5)
            if seat == viewer:
                legal = before["players"][viewer]["legal"]
                discards = [a.split()[1] for a in legal if a.startswith("PLAY ")]
                check(tile in discards, "physical play absent from C++ judge")
                gt = view(board, viewer)
                comparable = not any(len(p) == 4 for p in gt["melds"][0])
                b10 = metrics.lesson.compare(gt) if comparable else None
                turns.append(dict(start=math.ceil(events[i-1]["time"]*5),
                                  deadline_frame=math.ceil(move["time"]*5)-1, landing=landing,
                                  gt_view=gt, legal=discards, played_tile=tile,
                                  b10_applicable=comparable, gt_b10=b10,
                                  b10_skip_reason=None if comparable else "self_kong_lock"))
            else:
                legal = after["players"][viewer]["legal"]
                opps.append(dict(event_index=i, tile=tile, from_seat=(seat-viewer)%4,
                                 landing_frame=landing, window_end_frame=math.ceil(events[i+1]["time"]*5)-1,
                                 legal_calls=call_types(legal), judge_legal=legal))
        before, board = after, updated
    check(board["done"] and board["scores"] == record["scores"] and board["ledger"] == record["ledger"]
          and len(turns)+len(opps) == len(plays), "incomplete judge replay")
    return dict(turns=turns, call_opportunities=opps, draws=draws)


def supplements(labels, draws, tips):
    """Own draws, separate from reactions to opposing discards and from B10."""
    viewer, events = labels["config"]["seat"], labels["events"]
    indices = [i for i,e in enumerate(events) if e["seat"] == viewer and e["action"] == "DRAW"]
    check(len(draws) == len(indices), "own draws disagree with judge")
    remaining = [p for p in tips if p["kind"] == "supplement"]
    windows = []
    for i, draw in zip(indices, draws, strict=True):
        start = math.ceil(events[i]["time"] * 5)
        stop = math.ceil(events[i+1]["time"] * 5)
        cues = [p for p in remaining if start <= p["start"] < stop]
        remaining = [p for p in remaining if p not in cues]
        legal = [a.split()[1] for a in draw["legal"] if a.startswith("BU ")]
        good = [p for p in cues if p["tile"] in legal and p["form"] ==
                ("upgrade" if p["tile"] in draw["pungs"] else "hand")]
        if cues or legal:
            windows.append(dict(**draw, start=start, stop=stop, cues=cues, hit=bool(good),
                                eligible=bool(legal), invalid=len(cues)-len(good)))
    return dict(draws=len(draws), windows=windows, outside=remaining)


def audit(job, data):
    labels = read(job / "events.json")
    viewer = labels["config"]["seat"]
    gt = truth(read(job/"record.json"), labels)
    n = labels["video"]["frames"]
    check(len(data["rows"]) == len(data["live_turns"]) == n, "truncated video")
    # For v1.3 use cues captured during the original forward pass. Legacy v1.2
    # caches only contain inputs to the presenter.
    if "presented" in data:
        rows = data["presented"]
    else:
        presenter = Presenter()
        rows = [presenter.step(r) for r in data["rows"]]
    check(len(rows) == n and all(r["i"] == i for i, r in enumerate(rows)), "incomplete cues")
    check(all(r["board"] == t["view"] and data["rows"][i]["best"] == t["discard"]
              and t["source_frame"] <= t["decision_frame"] == i
              for i, (r, t) in enumerate(zip(rows, data["live_turns"]))), "misaligned or noncausal trace")
    tips = [r["tip"] for r in rows if r["tip"] and r["tip"]["start"] == r["i"]]
    starts = [p for p in tips if p["kind"] == "play"]
    alerts = [data["rows"][p["start"]]["call"] for p in tips if p["kind"] == "call"]
    wanted = {p["start"] for p in starts} | {t["deadline_frame"] for t in gt["turns"]}
    path = job/"frames.jsonl"
    physical = metrics._labels(path if path.exists() else job/"frames.jsonl.gz", wanted, n)
    def in_hand(f, tile):
        return (viewer, "hand", tile) in physical[f].values()
    absent = [p for p in starts if not in_hand(p["start"], p["tile"])]
    turns = []
    for t in gt["turns"]:
        f = t["deadline_frame"]
        check(Counter(c for s, z, c in physical[f].values() if s == viewer and z == "hand")
              == Counter(t["gt_view"]["hand"]), "physical/judge hand mismatch")
        pred = data["live_turns"][f]
        first = next((p for p in starts if t["start"] <= p["start"] <= f), None)
        if first:
            starts.remove(first)
        board = metrics._state(pred["view"], t["gt_view"])
        best = t["gt_b10"]["best"] if t["gt_b10"] else None
        turns.append(dict(frame=f, landing=t["landing"], first=first, best=best,
                          legal=t["legal"], played=t["played_tile"], discard=pred["discard"],
                          first_correct=bool(first and best and first["tile"] == best),
                          illegal=bool(first and first["tile"] not in t["legal"]),
                          exact=board["board_exact"], hand=board["hand_exact"],
                          river=board["river_exact"], meld=board["meld_exact"],
                          look=any(p["kind"] == "look" and t["start"] <= p["start"] <= f for p in tips),
                          stale=(rows[t["landing"]]["tip"] or {}).get("kind") == "play",
                          expected=t["gt_view"], observed=pred["view"]))
    calls, extra = metrics._score_calls(gt["call_opportunities"], alerts)
    for call, opp in zip(calls, gt["call_opportunities"], strict=True):
        call.update(opp)
    extra_review = {}
    if "kong_option" in data["rows"][0]:
        extra_review["supplements"] = supplements(labels, gt["draws"], tips)
    return dict(clip=job.name, frames=n, turns=turns, calls=calls, **extra_review,
                extra_plays=starts, absent=absent, extra_calls=extra,
                heals=data["heals"], looks=[p["start"] for p in tips if p["kind"] == "look"],
                groups=[dict(frame=r["i"], **e) for r in rows for e in r["events"]
                        if e["kind"] in ("meld", "upgrade", "fix")])


def summarize(games):
    turns = [t for g in games for t in g["turns"]]
    calls = [c for g in games for c in g["calls"]]
    errors = recovered = longest = 0
    for game in games:
        run = 0
        for t in game["turns"]:
            if run:
                errors += 1
                recovered += int(t["exact"])
            run = 0 if t["exact"] else run + 1
            longest = max(longest, run)
    return dict(games=len(games), frames=sum(g["frames"] for g in games), turns=len(turns),
                exact=sum(t["exact"] for t in turns), first=sum(bool(t["first"]) for t in turns),
                b10_comparable=sum(bool(t["best"]) for t in turns),
                first_correct=sum(t["first_correct"] for t in turns),
                absent=sum(len(g["absent"]) for g in games), illegal=sum(t["illegal"] for t in turns),
                stale=sum(t["stale"] for t in turns), extra_plays=sum(len(g["extra_plays"]) for g in games),
                opportunities=sum(bool(c["legal_calls"]) for c in calls), hits=sum(c["hit"] for c in calls),
                exact_calls=sum(c["exact"] for c in calls), negatives=sum(not c["legal_calls"] for c in calls),
                false_calls=sum(c["fp"] for c in calls), extra_calls=sum(len(g["extra_calls"]) for g in games),
                by_action={a:dict(eligible=sum(a in c["legal_calls"] for c in calls),
                                  hits=sum(a in c["legal_calls"] and any(a in p["calls"] for p in c["alerts"])
                                           for c in calls)) for a in sorted(metrics.CALLS)},
                max_consecutive_errors=longest, errors_with_followup=errors, exact_next_turn=recovered)
