"""Companion scoring at 5 fps. Only extract_game_truth opens answer files.

Live turns are in viewer-discard order, exactly one response per deadline.
Offline entries are keyed by deadline. Rates use counts pooled across games.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from brain.vision.tiles import lesson, public_rules
from .manifest import COHORTS, require_unlocked, v23_trials


class BoardView(TypedDict):
    rule: Literal["cs-v1"]
    missing: Literal[""]
    hand: list[str]
    rivers: list[list[str]]
    melds: list[list[list[str]]]


class LiveTurn(TypedDict):
    status: Literal["play", "glimpse_request"]
    discard: NotRequired[str | None]
    view: BoardView
    decision_frame: int
    source_frame: int
    confidence: float
    reason: str


class CallAlert(TypedDict):
    frame: int
    from_seat: int
    tile: str
    calls: list[str]
    confidence: float


class OfflineTurn(TypedDict):
    deadline_frame: int
    view: BoardView
    discard: str


class Runtime(TypedDict):
    elapsed_s: float
    frames: int
    ms_per_frame: float
    peak_rss_mb: float


class CompanionGamePrediction(TypedDict):
    live_turns: list[LiveTurn]
    live_calls: list[CallAlert]
    offline_turns: NotRequired[list[OfflineTurn]]
    runtime: NotRequired[Runtime]


CALLS = frozenset(("HU", "GANG", "PENG", "CHI"))
KONG = {"BU", "OPEN", "GANG"}
FACES = public_rules.FACES


@lru_cache(maxsize=8192)
def _groups(tiles):
    """Consume the lowest remaining face as a triplet or a run."""
    if not tiles:
        return True
    first = tiles[0]
    if tiles.count(first) >= 3 and _groups(tiles[3:]):
        return True
    rest = list(tiles[1:])
    for offset in (1, 2):
        other = first[0] + str(int(first[1]) + offset)
        if other not in rest:
            return False
        rest.remove(other)
    return _groups(tuple(rest))


def _legacy_hu(hand, melds):
    """regional::handScore(missing=-1, gold=false), including quads as two pairs."""
    if len(hand) + 3 * len(melds) != 14:
        return False
    counts = Counter(hand)
    if not melds and all(n % 2 == 0 for n in counts.values()):
        return True
    pure = len({c[0] for c in hand + [c for group in melds for c in group]}) == 1
    triples = all(len(set(group)) == 1 for group in melds)
    for eye, n in counts.items():
        if n < 2:
            continue
        rest = counts - Counter({eye: 2})
        if triples and all(k % 3 == 0 for k in rest.values()):
            return True
        if (pure or eye[1] in "258") and _groups(tuple(sorted(rest.elements()))):
            return True
    return False


def legal_calls(hand, melds, from_seat, tile, wall_remaining=1, *, locked=False):
    """Legacy Table::snapshot for a PLAY. BU and optional OPEN both map to GANG.

    Incomplete visual hands can still show a pair or run, never a complete HU.
    A supplement (BU) does not lock the seat. Only OPEN does.
    """
    if from_seat not in (1, 2, 3) or tile not in FACES:
        raise ValueError("expected opponent discard")
    counts = Counter(hand)
    owned = counts + Counter(c for group in melds for c in group)
    if owned[tile] >= 4 or not owned.keys() <= FACES or any(n > 4 for n in owned.values()):
        return set()
    calls = set()
    if _legacy_hu(list(counts.elements()) + [tile], melds):
        calls.add("HU")
    if locked or wall_remaining <= 0:
        return calls
    if counts[tile] >= 2:
        calls.add("PENG")
    if counts[tile] == 3:
        calls.add("GANG")
    if from_seat == 3:
        rank = int(tile[1])
        for start in range(max(1, rank - 2), min(rank, 7) + 1):
            if all(counts[tile[0] + str(n)] for n in range(start, start + 3) if n != rank):
                calls.add("CHI")
    return calls


def _labels(path, wanted, n):
    labels = {}
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as stream:
        count = 0
        for i, line in enumerate(stream):
            count += 1
            if i not in wanted:
                continue
            frame = json.loads(line)
            if frame["frame"] != i or abs(frame["t_ms"] - 200*i) > 1:
                raise ValueError("misaligned physical frame")
            labels[i] = {t["id"]: (t["seat"], t["zone"], t["code"]) for t in frame["tiles"]}
    if count != n or labels.keys() != wanted:
        raise ValueError("missing frames")
    return labels


def _physical_view(tiles, viewer, packs, played):
    # Physical IDs recover meld boundaries and river order, including claims.
    hand = sorted(c for s, z, c in tiles.values() if z == "hand" and s == viewer)
    rivers, melds = [[] for _ in range(4)], [[] for _ in range(4)]
    for key in played:
        seat, zone, code = tiles[key]
        if zone == "river":
            rivers[(seat - viewer) % 4].append(code)
    for seat, groups in enumerate(packs):
        for group in groups:
            if any(tiles[k][:2] != (seat, "meld") for k in group):
                raise ValueError("meld IDs disagree with physical frame")
            melds[(seat - viewer) % 4].append(sorted(tiles[k][2] for k in group))
    view = BoardView(rule="cs-v1", missing="", hand=hand, rivers=rivers, melds=melds)
    expected = Counter((z, (s - viewer) % 4, c) for s, z, c in tiles.values()
                       if z in ("river", "meld"))
    if _public(view) != expected:
        raise ValueError("public frame mismatch")
    return view


def _response(events, i, viewer):
    # Legacy records the bird reveal *before* the winner's HU.
    j = i + 1
    if events[j]["action"] == "BIRD":
        j += 1
    action = events[j]
    if action["seat"] != viewer:
        return None
    op = action["action"]
    if op in KONG:
        return "GANG"
    return op if op in CALLS else None


def extract_game_truth(game_entry):
    """Reconstruct the physical view at the last pre-motion frame or first landed frame."""
    require_unlocked(game_entry)
    data = json.loads(Path(game_entry["events_path"]).read_bytes())
    events, cfg, video = data["events"], data["config"], data["video"]
    viewer = game_entry["viewer"]
    if (cfg["seat"] != viewer or cfg["rule"] != "cs" or cfg.get("version", "cs-v1") != "cs-v1"
            or video["format"][2] != 5):
        raise ValueError("wrong rule, viewer or fps")
    decisions = v23_trials.trials.decisions(events, viewer, 5)
    deadlines = [t["frame"] for t in decisions]
    if deadlines != [t["frame"] for t in game_entry["turns"]]:
        raise ValueError("viewer deadlines differ from baseline")
    landings = {i: math.ceil(e["end"] * 5) for i, e in enumerate(events)
                if e["action"] == "PLAY" and e["seat"] != viewer}
    wanted = set(deadlines) | set(landings.values())
    labels = _labels(Path(game_entry["frames_path"]), wanted, video["frames"])
    turns, opportunities, played = [], [], []
    packs = [[] for _ in range(4)]
    remaining = 108 - 4 * 13 - 2  # two reserved birds
    locked = False
    for i, e in enumerate(events):
        seat, op = e["seat"], e["action"]
        if op == "DRAW":
            remaining -= 1
        elif op in KONG or op in ("CHI", "PENG"):
            packs[seat].append(list(e["tiles"]))
            if op == "OPEN" and seat == viewer:
                locked = True
        elif op == "UPGRADE":
            # Identify the prior pung from its physical faces at the next sample.
            later = next((f for f in sorted(wanted) if f >= math.ceil(e["end"] * 5)), None)
            if later is not None:
                group, = (p for p in packs[seat] if len(p) == 3
                          and all(labels[later][k][2] == e["code"] for k in p))
                group.extend(e["tiles"])
        if op != "PLAY":
            continue
        key, = e["tiles"]
        tile = e["code"]
        if seat == viewer:
            f = deadlines[len(turns)]
            if labels[f][key] != (viewer, "hand", tile):
                raise ValueError("played tile missing before motion")
            view = _physical_view(labels[f], viewer, packs, played)
            skip = any(len(p) == 4 for p in view["melds"][0])
            previous = events[i - 1]
            turns.append(dict(deadline_frame=f, played_tile=tile, gt_view=view,
                              previous_action=previous["action"], previous_code=previous.get("code"),
                              b10_applicable=not skip, gt_b10=None if skip else lesson.compare(view),
                              b10_skip_reason="self_kong_lock" if skip else None))
        played.append(key)
        if seat == viewer:
            continue
        f = landings[i]
        if labels[f][key] != (seat, "river", tile):
            raise ValueError("discard not landed at ceil(end * 5)")
        view = _physical_view(labels[f], viewer, packs, played)
        hand, melds = view["hand"], view["melds"][0]
        if len(hand) + 3 * len(melds) != 13:
            raise ValueError("incomplete viewer response hand")
        relative = (seat - viewer) % 4
        calls = legal_calls(hand, melds, relative, tile, remaining, locked=locked)
        actual = _response(events, i, viewer)
        if actual and actual not in calls:
            raise ValueError(f"unrecognized legal response {i}: {actual}")
        # Last frame before the next action begins, even if it is a bird reveal.
        stop = math.ceil(events[i + 1]["time"] * 5) - 1
        if stop < f:
            raise ValueError("empty call window")
        opportunities.append(dict(event_index=i, from_seat=relative, tile=tile, landing_frame=f,
                                  window_end_frame=stop, gt_viewer_hand=hand, gt_viewer_melds=melds,
                                  wall_remaining=remaining, legal_calls=sorted(calls),
                                  actual_viewer_action=actual))
    return dict(clip=game_entry["clip"], group=game_entry["group"], cohort=game_entry["cohort"],
                frames=video["frames"], turns=turns, call_opportunities=opportunities)


def _public(view):
    counts = Counter(("river", s, c) for s, river in enumerate(view["rivers"]) for c in river)
    counts.update(("meld", s, c) for s, groups in enumerate(view["melds"]) for p in groups for c in p)
    return counts


def public_f1(view, truth):
    a, b = _public(view), _public(truth)
    size = a.total() + b.total()
    return 2 * (a & b).total() / size if size else 1.0


def _frame(f):
    return type(f) is int and f >= 0


def _check_confidence(row):
    value = row.get("confidence")
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("expected confidence in [0, 1]")


def _state(view, gt):
    if (view["rule"] != "cs-v1" or view["missing"] != ""
            or len(view["melds"]) != 4 or len(view["rivers"]) != 4):
        raise ValueError("expected a Changsha view")
    hand = Counter(view["hand"])
    target = Counter(gt["hand"])
    rivers = all(Counter(a) == Counter(b) for a, b in zip(view["rivers"], gt["rivers"], strict=True))
    # Score public F1 by seat/zone/face, but preserve meld group boundaries for exactness.
    def groups(board):
        return Counter((seat, tuple(sorted(g))) for seat, side in enumerate(board["melds"]) for g in side)
    predicted, expected = groups(view), groups(gt)
    missing_melds = [list(g) for s, g in (expected - predicted).elements() if s == 0]
    return dict(hand_exact=hand == target, board_exact=hand == target and rivers and predicted == expected,
                river_exact=rivers, meld_exact=predicted == expected, public_f1=public_f1(view, gt),
                missing_own_melds=missing_melds,
                missing_tiles=sorted((target-hand).elements()), extra_tiles=sorted((hand-target).elements()))


def _turn(t, p):
    f, d, s = t["deadline_frame"], p["decision_frame"], p["source_frame"]
    if not (_frame(d) and _frame(s) and s <= d <= f and p.get("deadline_frame", f) == f):
        raise ValueError(f"noncausal or misaligned turn: source={s}, decision={d}, deadline={f}")
    _check_confidence(p)
    play = p["status"] == "play"
    discard = p.get("discard")
    if (p["status"] not in ("play", "glimpse_request") or not isinstance(p.get("reason"), str)
            or (play and discard not in FACES)
            or (not play and discard is not None)):
        raise ValueError("invalid play/glimpse response")
    gt, view = t["gt_view"], p["view"]
    legal = play and discard in gt["hand"]
    b10 = t["gt_b10"] if t["b10_applicable"] else None
    best = b10["best"] if b10 else None
    row = dict(deadline_frame=f, playable=play, legal=legal, b10_applicable=bool(b10),
               optimal=legal and discard == best, best=best, discard=discard,
               shanten_delta=None, ukeire_loss=None, **_state(view, gt))
    if legal and b10:
        options = {x["code"]: x for x in b10["choices"]}
        actual, optimum = options[discard], options[best]
        row["shanten_delta"] = actual["distance"] - optimum["distance"]
        row["ukeire_loss"] = max(0, sum(optimum["draws"].values()) - sum(actual["draws"].values()))
    reasons = []
    if not legal or (b10 and not row["optimal"]):
        if t.get("b10_skip_reason") == "self_kong_lock" or any(len(g) == 4 for g in view["melds"][0]):
            reasons.append("self_kong_lock")
        # Following a missed call, tiles belonging to the absent meld can remain
        # in hand. Treat those copies as one meld error, not misread faces.
        residue = Counter(c for group in row["missing_own_melds"] for c in group)
        if not row["hand_exact"] and not (residue and not row["missing_tiles"]
                                          and Counter(row["extra_tiles"]) <= residue):
            reasons.append("hand_missing_tiles" if len(view["hand"]) < len(gt["hand"]) else "hand_wrong_tile")
        if not row["meld_exact"]:
            reasons.append("public_meld_error")
        if not row["river_exact"]:
            reasons.append("public_river_error")
        if not reasons:
            # Includes the strict teaching gate declining a physically correct view.
            reasons.append("missed_turn_detection" if not play else "policy_disagreement")
    row["causes"] = reasons
    row["root_cause"] = reasons[0] if reasons else None
    return row


def _score_calls(opps, alerts):
    rows = [dict(event_index=o["event_index"], legal_calls=sorted(o["legal_calls"]),
                 hit=False, exact=False, fp=False, latency=None, alerts=[]) for o in opps]
    spurious = []
    for alert in alerts:
        f = alert["frame"]
        _check_confidence(alert)
        calls = set(alert["calls"])
        if (not _frame(f) or not _frame(alert.get("source_frame", f))
                or alert.get("source_frame", f) > f or not calls or not calls <= CALLS
                or not isinstance(alert["calls"], list) or len(calls) != len(alert["calls"])
                or alert["from_seat"] not in (1, 2, 3) or alert["tile"] not in FACES):
            raise ValueError("invalid call alert or future evidence")
        for o, row in zip(opps, rows):
            if (o["landing_frame"] - 1 <= f <= o["window_end_frame"]
                    and (o["from_seat"], o["tile"]) == (alert["from_seat"], alert["tile"])):
                row["alerts"].append(alert)
                legal = set(o["legal_calls"])
                if not legal:
                    row["fp"] = True
                elif calls & legal:
                    row["hit"] = True
                    row["exact"] |= calls == legal
                    delta = f - o["landing_frame"]
                    if row["latency"] is None or delta < row["latency"]:
                        row["latency"] = delta
                break
        else:
            spurious.append(alert)
    return rows, spurious


def _ratio(n, d):
    return n / max(1, d)


def _summary(games):
    turns = [t for g in games for t in g["turns"]]
    n = len(turns)
    def count(field):
        return sum(bool(t[field]) for t in turns)
    plays, legal = count("playable"), count("legal")
    illegal, applicable = plays - legal, count("b10_applicable")
    playable = sum(t["playable"] and t["b10_applicable"] for t in turns)
    compared = [t for t in turns if t["shanten_delta"] is not None]
    optimal = count("optimal")
    zero = sum(t["shanten_delta"] <= 0 for t in compared)
    errors = [t for t in turns if not t["board_exact"]]
    followups = [t for t in errors if t["healed_next_turn"] is not None]
    causes = Counter(t["root_cause"] for t in turns if t["root_cause"])
    out = dict(games=len(games), total_turns=n, playable_turns=plays, legal_plays=legal,
               illegal_plays=illegal, glimpse_requests=n-plays,
               legal_playable_coverage=_ratio(legal, n), illegal_play_rate=_ratio(illegal, plays),
               illegal_play_rate_all=_ratio(illegal, n), b10_applicable_turns=applicable,
               playable_b10_turns=playable, legal_b10_turns=len(compared), optimal_matches=optimal,
               zero_shanten_loss_count=zero,
               mean_ukeire_loss=_ratio(sum(t["ukeire_loss"] for t in compared), len(compared)),
               conditional_optimal_rate=_ratio(optimal, playable),
               unconditional_optimal_rate=_ratio(optimal, applicable),
               conditional_zero_shanten_rate=_ratio(zero, playable),
               legal_only_optimal_rate=_ratio(optimal, len(compared)),
               legal_only_zero_shanten_rate=_ratio(zero, len(compared)),
               hand_exact_rate=_ratio(count("hand_exact"), n),
               board_exact_rate=_ratio(count("board_exact"), n),
               mean_public_f1=_ratio(sum(t["public_f1"] for t in turns), n),
               board_errors=len(errors), errors_with_followup=len(followups),
               mean_persistence_turns=_ratio(sum(t["persistence_turns"] for t in errors), len(errors)),
               healed_next_turn_rate=_ratio(sum(t["healed_next_turn"] for t in followups), len(followups)),
               root_causes=dict(causes))
    calls = [r for g in games for r in g["calls"]]
    positive = sum(bool(r["legal_calls"]) for r in calls)
    negative = len(calls) - positive
    hits = [r for r in calls if r["hit"]]
    fps = sum(r["fp"] for r in calls)
    exact = sum(r["exact"] for r in calls)
    by_type = {}
    for action in sorted(CALLS):
        eligible = [r for r in calls if action in r["legal_calls"]]
        found = sum(any(action in a["calls"] for a in r["alerts"]) for r in eligible)
        by_type[action] = dict(opportunities=len(eligible), hits=found, recall=_ratio(found, len(eligible)))
    out.update(total_opponent_discards=len(calls), positive_opps=positive, negative_opps=negative,
               call_hits=len(hits), call_exact_hits=exact, call_recall=_ratio(len(hits), positive),
               call_exact_set_recall=_ratio(exact, positive),
               call_fp_on_negative=fps, call_fp_rate=_ratio(fps, negative),
               spurious_calls=sum(len(g["spurious_alerts"]) for g in games),
               mean_call_latency_frames=(sum(r["latency"] for r in hits) / len(hits) if hits else None),
               call_by_type=by_type)
    if any("offline" in g for g in games):
        offline = [r for g in games for r in g.get("offline", [])]
        for key in ("hand_exact", "board_exact", "public_f1", "b10_optimal"):
            out["offline_" + key + ("" if key == "public_f1" else "_rate")] = _ratio(
                sum(r[key] for r in offline),
                sum(r["applicable"] for r in offline) if key == "b10_optimal" else len(offline))
        out["offline_total_turns"] = len(offline)
    return out


def score_game(truth, prediction: CompanionGamePrediction):
    """Fail closed on missing, extra or late turns. No retrospective live substitutions."""
    turns = [_turn(t, p) for t, p in zip(truth["turns"], prediction["live_turns"], strict=True)]
    # Each erroneous turn is an anchor. Runs end at game boundaries, never across them.
    run = 0
    for i in reversed(range(len(turns))):
        row = turns[i]
        run = 0 if row["board_exact"] else run + 1
        row["persistence_turns"] = run
        row["healed_next_turn"] = turns[i+1]["board_exact"] if run and i+1 < len(turns) else None
    calls, spurious = _score_calls(truth["call_opportunities"], prediction["live_calls"])
    result = dict(clip=truth.get("clip"), cohort=truth.get("cohort"), group=truth.get("group"),
                  turns=turns, calls=calls, spurious_alerts=spurious)
    if "offline_turns" in prediction:
        offline = prediction["offline_turns"]
        by_frame = {p["deadline_frame"]: p for p in offline}
        if len(by_frame) != len(offline) or set(by_frame) != {t["deadline_frame"] for t in truth["turns"]}:
            raise ValueError("offline deadline mismatch")
        result["offline"] = []
        for t in truth["turns"]:
            p = by_frame[t["deadline_frame"]]
            result["offline"].append(dict(**_state(p["view"], t["gt_view"]),
                applicable=t["b10_applicable"],
                b10_optimal=t["b10_applicable"] and p["discard"] == t["gt_b10"]["best"]))
    result.update(_summary([result]))
    return result


def aggregate_scores(scores):
    """Micro-averages for all games, each difficulty, each cohort and their intersections."""
    games = list(scores)
    result = {"all": _summary(games)}
    for group in ("regular", "stress"):
        result[group] = _summary([g for g in games if g["group"] == group])
    for cohort in COHORTS:
        subset = [g for g in games if g["cohort"] == cohort]
        result[cohort] = _summary(subset)
        for group in ("regular", "stress"):
            result[cohort + "_" + group] = _summary([g for g in subset if g["group"] == group])
    return result
