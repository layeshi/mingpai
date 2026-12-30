"""V22.3 post-score diagnostics only. No ledger edits, advice or release path.

A uses the sealed observation prefix and the wearer's rule/lack branch. Only
the grader joins predictions to deadlines, answers and played tiles. B is a
separate function stress test on the historical post-score cohort.
"""

import argparse
import gzip
import hashlib
import json
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path

if __package__:
    from .lesson import compare
    from .lesson_policy import eligibility
else:
    from lesson import compare
    from lesson_policy import eligibility

ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ROOT / "brain/evidence/vision-public/holdout"
CACHE = ROOT / "build/v21/new"
EXACT = "tier1_exact"
BEST = "tier2_best_only"
ORDER = ("best_changed", "legal_changed", BEST, EXACT)
UNKNOWN = "unbounded"
SEQUENCE = "出牌顺序有缺口"
SOURCE = "来源弃牌未确认"
QUESTION = "弃牌座位待核对"
TILES = tuple(s + str(i) for s in "WBT" for i in range(1, 10))


def unbounded(reason):
    return {"tier": UNKNOWN, "reason": reason}


def choices(out):
    return {x["code"]: x for x in out["choices"]}


def compare_outputs(outputs):
    """Evaluate the whole choice table, including draws absent in one branch."""
    tables = [choices(o) for o in outputs]
    if not tables or any(
        not t or o["best"] not in t or len(t) != len(o["choices"]) for t, o in zip(tables, outputs)
    ):
        return unbounded("无合法选择或输出不完整")
    if any(t.keys() != tables[0].keys() for t in tables):
        return {"tier": "legal_changed"}
    if len({o["best"] for o in outputs}) > 1:
        return {"tier": "best_changed"}
    bands = {}
    max_total = max_tile = 0
    for code in sorted(tables[0]):
        if len({t[code]["distance"] for t in tables}) != 1:
            return unbounded("向听变化，超出仅进张差异的范围")
        draws = [t[code]["draws"] for t in tables]
        if all(d == draws[0] for d in draws):
            continue
        totals = [sum(d.values()) for d in draws]
        max_total = max(max_total, max(totals) - min(totals))
        varying = {}
        for tile in sorted(set().union(*draws)):
            counts = [d.get(tile, 0) for d in draws]
            if min(counts) != max(counts):
                varying[tile] = [min(counts), max(counts)]
                max_tile = max(max_tile, max(counts) - min(counts))
        bands[code] = {"total": [min(totals), max(totals)], "draws": varying}
    return {
        "tier": BEST if bands else EXACT,
        "best": outputs[0]["best"],
        "legal": sorted(tables[0]),
        "draw_bands": bands,
        "max_draw_delta": max_total,
        "max_per_tile_delta": max_tile,
    }


def classify(views, complete, compare=compare):
    """Never discard a failed branch or treat a partial search as consensus."""
    if complete is not True or not views:
        return unbounded("争议未穷尽或空集")
    try:
        if len({tuple(sorted(v["hand"])) for v in views}) != 1:
            return unbounded("手牌有歧义")
        if len({(v["rule"], v["missing"]) for v in views}) != 1:
            return unbounded("规则或定缺有歧义")
        outputs = [compare(v) for v in views]
        result = compare_outputs(outputs)
    except (KeyError, TypeError, ValueError, RuntimeError, TimeoutError) as exc:
        return unbounded(f"B10 分支失败或超时 ({type(exc).__name__})")
    result["branches"] = [{"view": v, "output": o} for v, o in zip(views, outputs)]
    return result


def state_key(v):
    """The five B10 fields. Preserve seats, multiplicity and group boundaries."""
    return (
        v["rule"],
        v["missing"],
        tuple(sorted(v["hand"])),
        tuple(tuple(sorted(r)) for r in v["rivers"]),
        tuple(tuple(sorted(tuple(sorted(g)) for g in seat)) for seat in v["melds"]),
    )


def alter_river(view, seat, code, target=None):
    """Move/remove exactly one copy in a detached view, never a live book."""
    v = deepcopy(view)
    v["rivers"][seat].remove(code)
    if target is not None:
        v["rivers"][target].append(code)
    return v


def hand(row):
    return Counter(
        t["code"] for t in row["memory"]["items"] if t["zone"] == "hand" and t["seat"] == 0
    )


def public_counts(view):
    counts = Counter(("river", s, c) for s, r in enumerate(view["rivers"]) for c in r)
    counts.update(("meld", s, c) for s, m in enumerate(view["melds"]) for g in m for c in g)
    return counts


def discard(row):
    events = [e for e in row["changes"] if e["kind"] == "discard"]
    return events[0] if len(events) == 1 else None


def has_discard(row):
    return any(e["kind"] == "discard" for e in row["changes"])


def seat_dispute(v, rows, gaps, seen):
    """Two adjacent order alarms must bracket ONE observed discard.

    Both owners must have direct face/seat reads before the next landing.
    A later memory rewrite, a guessed seat or two unrelated gaps won't do.
    """
    first, second = gaps
    middle, end = first["frame"], second["frame"]
    if second["start"] != middle or not first["start"] < middle < end:
        return None
    e, after = discard(rows[middle]), discard(rows[end])
    if not e or not after or any(has_discard(r) for r in rows[middle + 1 : end]):
        return None
    old, new, code = e["seat"], first["expected"], e["code"]
    if (
        old not in range(4)
        or new not in range(4)
        or old == new
        or after["seat"] != (new + 1) % 4
        or second["expected"] != (old + 1) % 4
        or code not in v["rivers"][old]
    ):
        return None
    witnesses = {}
    for row in rows[middle:]:
        for t in row["tiles"]:
            if (
                t["id"] == e["id"]
                and t["zone"] == "river"
                and t["state"] == "clear"
                and t["code"] == code
                and t["seat"] is not None
            ):
                witnesses.setdefault(t["seat"], row["frame"])
    if set(witnesses) != {old, new} or max(witnesses.values()) >= end:
        return None
    moved = alter_river(v, old, code, new)
    if seen not in (public_counts(v), public_counts(moved)):
        return None
    evidence = {
        "kind": "seat",
        "tile": code,
        "track": e["id"],
        "seat_first_read": witnesses,
        "landing": middle,
        "next_landing": end,
    }
    return [v, moved], evidence


def claim_dispute(v, rows, pending, gaps, seen):
    """Close a *specific* source dispute using the pre-call and post-call hands.

    A pending seat question is absent from the raw rivers. If it is the very
    source transferred to the confirmed set, all source labels project onto
    one B10 view. Never add a second unseen discard to make two views.
    """
    sets = [(key, f) for key, f, why in pending if why == SOURCE]
    questions = [(key, f) for key, f, why in pending if why == QUESTION]
    if len(sets) != 1 or len(questions) > 1 or len(pending) != 1 + len(questions):
        return None
    key, at = sets[0]
    packs = [
        p
        for p in rows[at]["memory"]["packs"]
        if key == f"set-{p['pack']}-{at}" and p["seat"] == 0 and not p["disputed"]
    ]
    if len(packs) != 1:
        return None
    pack = packs[0]
    group = Counter(pack["codes"])
    if sum(group.values()) != 3 or group not in map(Counter, v["melds"][0]):
        return None
    if questions and not gaps:
        key, start = questions[0]
        candidates = [
            t
            for t in rows[start]["tiles"]
            if t.get("seat_pending") and key == f"question-{t['id']}" and t["zone"] == "river"
        ]
        if len(candidates) != 1:
            return None
        source = candidates[0]
    elif not questions and len(gaps) == 1:
        start = gaps[0]["start"]
        source = discard(rows[start])
    else:
        return None
    if not source or not 0 < start < at or at - start > 25:
        return None
    track, code = source["id"], source["code"]
    if track not in pack["ids"] or not group[code]:
        return None
    reads = {
        t["seat"]
        for r in rows[start - 1 : start + 1]
        for t in r["tiles"]
        if t["id"] == track
        and t["zone"] == "river"
        and t["code"] == code
        and t["state"] == "clear"
        and t["seat"] is not None
    }
    if len(reads) != 1 or 0 in reads or (len(group) > 1 and reads != {3}):
        return None
    links = [
        r["frame"]
        for r in rows[start + 1 : at + 1]
        for e in r["changes"]
        if e["kind"] == "transfer"
        and e["id"] == track
        and e["previous"] == "river"
        and e["zone"] == "meld"
        and e["seat"] == 0
    ]
    # The pack can be confirmed one observation before the remainder.
    if questions and any(has_discard(r) for r in rows[start + 1 :]):
        return None
    before, after = hand(rows[start]), hand(rows[-1] if questions else rows[at])
    if len(links) != 1 or before + Counter([code]) != after + group:
        return None
    evidence = {
        "kind": "consumed_source",
        "track": track,
        "tile": code,
        "seat": min(reads),
        "landing": start,
        "transfer": links[0],
        "pack": at,
        "codes": pack["codes"],
    }
    if questions:
        if public_counts(v) == seen and after == Counter(v["hand"]):
            return [v], evidence
        return None

    # A confirmed transfer is still counted in its old river (a fifth copy).
    # An overlapping, out-of-turn river read matches an existing meld face.
    # Keep BOTH interpretations of that read: separate tile or duplicate.
    # No arbitrary unknown slot, no removal of a later same-face discard.
    other = gaps[0]["frame"]
    extra = discard(rows[other])
    seat = source["seat"]
    if (
        not extra
        or not start < other < links[0]
        or gaps[0]["expected"] != 0
        or [r["frame"] for r in rows[start + 1 : at + 1] if has_discard(r)] != [other]
        or seat not in reads
        or code not in v["rivers"][seat]
        or sum(n for (_, _, c), n in public_counts(v).items() if c == code) != 5
    ):
        return None
    s, face = extra["seat"], extra["code"]
    if (
        s not in range(4)
        or s == seat
        or face not in v["rivers"][s]
        or not any(
            p["seat"] == s and face in p["codes"] and not p["disputed"]
            for p in rows[start]["memory"]["packs"]
        )
        or not any(face in m for m in v["melds"][s])
        or not any(t["id"] == extra["id"] and t["zone"] == "river" for t in rows[start]["tiles"])
    ):
        return None
    kept = alter_river(v, seat, code)
    duplicate = alter_river(kept, s, face)
    if seen not in (public_counts(kept), public_counts(duplicate)):
        return None
    evidence.update(
        kind="consumed_and_overlap",
        overlapping_track=extra["id"],
        disputed_tile=face,
        disputed_seat=s,
        reported=other,
    )
    return [kept, duplicate], evidence


def diagnose(snapshot, rows, rule, missing):
    """Only the prefix up through the sealed source is passed to the builders."""
    f = snapshot.get("frame")
    raw = snapshot.get("raw")
    if not raw or f is None or not 0 <= f < len(rows):
        return unbounded("无已确认整手或阶段不明")
    rows = rows[: f + 1]
    m = rows[-1]["memory"]
    gaps, pending = snapshot["gaps"], snapshot["pending"]
    blocked = snapshot["blocked"]
    if "较长" in blocked or any("较长" in g["reason"] for g in gaps):
        return unbounded("长间隔")
    if any(k == "gap" for k, _, _ in pending):
        return unbounded("开局历史缺失")
    if any(g["reason"] != SEQUENCE for g in gaps) or blocked not in (
        SEQUENCE,
        "视觉与牌谱不一致",
        "牌谱同种牌超过四张",
        f"仍有 {len(pending)} 项待核对",
    ):
        return unbounded("离场、动作来源或阶段不明")
    if any(g["frame"] - g["start"] > 25 for g in gaps):
        return unbounded("顺序缺口超过五秒")
    active = snapshot.get("active") or []
    reveals = {x["seat"] for r in rows for x in r["reviews"] if x["reason"] == "reveal"}
    if (
        0 not in active
        or len(active) < 2
        or not reveals <= set(range(4))
        or set(active) != set(range(4)) - reveals
        or (rule != "sc-v1" and reveals)
    ):
        return unbounded("离场未确认")
    if (
        not eligibility(rule, "B10")["enabled"]
        or (missing not in ("W", "B", "T") if rule == "sc-v1" else missing != "")
        or (rule != "sc-v1" and any(len(p) == 4 for p in raw["melds"][0]))
    ):
        return unbounded("规则、定缺或锁牌不明")
    if (
        m["hand_pending"]
        or m["conflict"]
        or hand(rows[-1]) != Counter(raw["hand"])
        or len(raw["hand"]) + 3 * len(raw["melds"][0]) != 14
    ):
        return unbounded("手牌有歧义")
    if (
        any(not 0 <= g["start"] <= g["frame"] <= f for g in gaps)
        or any(not 0 <= at <= f for _, at, _ in pending)
        or any(r["segment"] != rows[-1]["segment"] for r in rows)
    ):
        return unbounded("非连续前缀")
    v = dict(deepcopy(raw), rule=rule, missing=missing)
    seen = Counter(
        (t["zone"], t["seat"], t["code"]) for t in m["items"] if t["zone"] in ("river", "meld")
    )
    closed = None
    if pending:
        closed = claim_dispute(v, rows, pending, gaps, seen)
    elif len(gaps) == 2:
        closed = seat_dispute(v, rows, gaps, seen)
    if not closed:
        return unbounded("来源或顺序未穷尽" if pending or gaps else "视觉分歧未成组")
    views, evidence = closed
    # V21 continuity.afterCall also accepts a stale hand only on the exact
    # pack frame with a verified two-tile subtraction and unchanged remainder.
    state = m["turn"]["state"]
    if state != "ready" and not (
        state == "stale"
        and evidence["kind"] == "consumed_source"
        and evidence["pack"] == f
        and confirmed_remainder(rows, evidence)
    ):
        return unbounded("普通弃牌阶段未确认")
    return dict(classify(views, complete=True), evidence=evidence)


def confirmed_remainder(rows, evidence):
    """Recheck both contributions and all retained IDs, using only this prefix."""
    last = rows[-1]
    transfers = [
        (r["frame"], e["id"], e["code"])
        for r in rows[evidence["landing"] :]
        for e in r["changes"]
        if e["kind"] == "transfer"
        and e["previous"] == "hand"
        and e["zone"] == "meld"
        and e["seat"] == 0
    ]
    if len(transfers) != 2:
        return False
    before = rows[transfers[0][0] - 1]["memory"]
    standing = [t for t in before["items"] if t["zone"] == "hand" and t["seat"] == 0]
    rest = {
        (t["id"], t["code"])
        for t in last["memory"]["items"]
        if t["zone"] == "hand" and t["seat"] == 0
    }
    given = {(i, c) for _, i, c in transfers}
    pack_ids = {
        i
        for pack in last["memory"]["packs"]
        if pack["seat"] == 0 and evidence["track"] in pack["ids"]
        for i in pack["ids"]
    }
    return (
        len(given) == 2
        and not given & rest
        and pack_ids == {evidence["track"], *(i for i, _ in given)}
        and Counter(c for _, c in given) + Counter([evidence["tile"]]) == Counter(evidence["codes"])
        and all(last["frame"] - t["frame"] <= 25 for t in standing)
        and {(t["id"], t["code"]) for t in standing} == rest | given
    )


def sweep(view):
    """B only. Invalid fifth copies do not authorize skipping any A branch."""
    ref = compare(view)
    best = ref["best"]
    original = choices(ref)[best]
    results, rejected = {}, []
    for tile in TILES:
        trial = deepcopy(view)
        trial["rivers"][1].append(tile)
        try:
            out = compare(trial)
        except ValueError:
            copies = view["hand"].count(tile) + sum(
                n for (_, _, c), n in public_counts(view).items() if c == tile
            )
            if copies != 4:
                raise
            rejected.append(tile)
            continue
        result = compare_outputs([ref, out])
        results[tile] = {
            "tier": result["tier"],
            "best": out["best"],
            "original_best_draws_changed": choices(out)[best]["draws"] != original["draws"],
        }
    return {
        "best": best,
        "valid": len(results),
        "rejected": rejected,
        "changed": {tile: r["best"] for tile, r in results.items() if r["best"] != best},
        "original_best_draws_changed": sum(
            r["original_best_draws_changed"] for r in results.values()
        ),
        "variants": results,
    }


def summarize_sweep(records):
    counts = Counter(r["tier"] for row in records for r in row["variants"].values())
    return {
        "hands": len(records),
        "attempted": len(records) * 27,
        "valid": sum(r["valid"] for r in records),
        "rejected": sum(len(r["rejected"]) for r in records),
        "best_changed_variants": sum(len(r["changed"]) for r in records),
        "best_changed_hands": sum(bool(r["changed"]) for r in records),
        "best_invariant_hands": sum(not r["changed"] for r in records),
        "original_best_draws_changed_hands": sum(
            bool(r["original_best_draws_changed"]) for r in records
        ),
        "original_best_draws_changed_variants": sum(
            r["original_best_draws_changed"] for r in records
        ),
        "long_gap_hands": sum(r["long_gap"] for r in records),
        "long_gap_best_changed": sum(r["long_gap"] and bool(r["changed"]) for r in records),
        "variant_tiers": {k: counts[k] for k in (*ORDER, UNKNOWN)},
    }


# Answer-side functions below. Never use a true view to add or prune a branch.
def true_view(frame, events, viewer, rule, missing):
    """Read the deadline annotation, grouping only public meld IDs by event."""
    rivers, melds = [[] for _ in range(4)], [[] for _ in range(4)]
    own, public = [], {}
    for t in frame["tiles"]:
        seat = (t["seat"] - viewer) % 4
        if t["zone"] == "hand" and t["seat"] == viewer:
            own.append(t["code"])
        elif t["zone"] == "river":
            rivers[seat].append(t["code"])
        elif t["zone"] == "meld":
            public[t["id"]] = (seat, t["code"])
    for e in events:
        if e["action"] not in ("CHI", "PENG", "GANG", "UPGRADE") or e["end"] > frame["frame"] / 5:
            continue
        seat = (e["seat"] - viewer) % 4
        group = []
        for i in e["tiles"]:
            owner, code = public.pop(i)
            if seat != owner:
                raise ValueError("真值副露归属冲突")
            group.append(code)
        if e["action"] == "UPGRADE":
            (pung,) = [m for m in melds[seat] if m == group * 3]
            pung.extend(group)
        else:
            melds[seat].append(group)
    if public:
        raise ValueError("真值副露未完全分组")
    return {"rule": rule, "missing": missing, "hand": own, "rivers": rivers, "melds": melds}


def audit_agreement(prediction, truth, actual, compare=compare):
    """Coverage and output agreement are different tests, even for Tier 1."""
    real = compare(truth)
    branches = prediction["branches"]
    outputs = [b["output"] for b in branches]
    covered = [i for i, b in enumerate(branches) if state_key(b["view"]) == state_key(truth)]
    checked = compare_outputs([*outputs, real])
    actual_best = [o["best"] == actual for o in outputs]
    actual_same = all(a == (real["best"] == actual) for a in actual_best)
    best_same = all(o["best"] == real["best"] for o in outputs)
    legal_same = all(choices(o).keys() == choices(real).keys() for o in outputs)
    if actual not in choices(real):
        raise ValueError("真值弃牌不在 B10 合法集合")
    full = checked["tier"] == EXACT
    return {
        "true_view": truth,
        "true_output": real,
        "true_state_covered": bool(covered),
        "matching_branches": covered,
        "true_best_agrees": best_same,
        "true_legal_agrees": legal_same,
        "true_details_match_all": full,
        "true_draws_within_bands": checked.get("draw_bands") == prediction["draw_bands"],
        "true_details_match_branches": [
            i for i, o in enumerate(outputs) if choices(o) == choices(real)
        ],
        "actual": actual,
        "actual_is_best": real["best"] == actual,
        "candidate_actual_is_best": actual_best,
        "actual_conclusion_agrees": actual_same,
        "tier1_false_agreement": prediction["tier"] == EXACT and not full,
        "tier2_false_best_agreement": prediction["tier"] == BEST
        and not (best_same and actual_same),
    }


def summarize_a(rows):
    disputed = [r for r in rows if r["tier"] in ORDER]
    agreements = [r for r in disputed if r["tier"] in (EXACT, BEST)]
    counts = Counter(r["tier"] for r in rows)
    summary = dict(
        hands=len(rows),
        strict_ok=sum(r["strict_ok"] for r in rows),
        timely_blocked=sum(r["timely_blocked"] for r in rows),
        timely_unbounded=sum(r["timely_blocked"] and r["tier"] == UNKNOWN for r in rows),
        bounded=len(disputed),
        multi_view=sum(len(r["branches"]) > 1 for r in disputed),
        **{k: counts[k] for k in (*ORDER, UNKNOWN)},
        unbounded_reasons=dict(Counter(r["reason"] for r in rows if r["tier"] == UNKNOWN)),
        audited=len(agreements),
        true_state_covered=sum(r["audit"]["true_state_covered"] for r in agreements),
        missing_true_branch=sum(not r["audit"]["true_state_covered"] for r in agreements),
        true_draws_within_bands=sum(r["audit"]["true_draws_within_bands"] for r in agreements),
        max_draw_delta=max((r["max_draw_delta"] for r in agreements), default=None),
        strict_overlap=sum(r["strict_ok"] for r in agreements),
    )
    for tier, label, error in (
        (EXACT, "tier1", "tier1_false_agreement"),
        (BEST, "tier2", "tier2_false_best_agreement"),
    ):
        group = [r for r in agreements if r["tier"] == tier]
        summary[error] = sum(r["audit"][error] for r in group)
        summary[error + "_rate"] = summary[error] / len(group) if group else None
        summary[label + "_covered"] = sum(r["audit"]["true_state_covered"] for r in group)
        summary[label + "_multi_view"] = sum(len(r["branches"]) > 1 for r in group)
        summary["potential_" + label + "_gain"] = sum(
            not r["strict_ok"]
            and r["audit"]["true_state_covered"]
            and r["audit"]["true_legal_agrees"]
            and not r["audit"][error]
            for r in group
        )
    return summary


def priority(rows):
    return [
        {"seed": r["seed"], "frame": r["frame"], "tier": tier, "kind": r["evidence"]["kind"]}
        for tier in ORDER
        for r in rows
        if r["tier"] == tier
    ]


def checked(path, sha):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"封存摘要不符 {path}")
    return path


def observe(plays, tracks, rule, missing):
    """Run on *all* observable paused triggers before matching to real turns."""
    targets = {}
    for play in plays:
        d = play["candidates"][missing]
        if d.get("raw") and d["blocked"]:
            targets.setdefault(d["frame"], []).append((play["frame"], d))
    predictions = {}
    if not targets:
        return predictions
    rows = []
    stop = max(targets)
    with gzip.open(tracks, "rb") as stream:
        for line in stream:
            row = json.loads(line)
            f = row["frame"]
            if f != len(rows):
                raise ValueError("观测帧不连续")
            rows.append(row)
            for reported, snapshot in targets.get(f, []):
                predictions[reported, f] = diagnose(snapshot, rows, rule, missing)
            if f == stop:
                break
    return predictions


def sweep_inputs(game, snapshots, rule, missing):
    """Reproduce the baseline selection independently of the A predictions."""
    for t in game["turns"]:
        a = t["candidate"]
        if a["ok"] or a["status"] != "局面与时点吻合":
            continue
        d = snapshots[a["reported"], a["source"]]
        metadata = {
            "seed": game["seed"],
            "frame": t["frame"],
            "source": a["source"],
            "long_gap": any("较长" in g["reason"] for g in d["gaps"]),
        }
        yield metadata, dict(deepcopy(d["raw"]), rule=rule, missing=missing)


def run():
    files = json.loads((ARCHIVE / "files.json").read_text())
    archive = checked(ARCHIVE / "games.json.gz", files["games.json.gz"])
    with gzip.open(archive) as f:
        games = [g for g in json.load(f) if g["group"] == "regular"]
    receipts = checked(ARCHIVE / "predictions.json", files["predictions.json"])
    seals = {s["clip"]: s for s in json.loads(receipts.read_text())}
    rows, sweep_cases = [], []
    start = time.perf_counter()
    for game in games:
        clip, viewer = game["clip"], game["viewer"]
        rule = game["rule"] + "-v1"
        job, folder = CACHE / game["batch"] / clip, CACHE / "sealed" / clip
        seal = seals[clip]
        data_sha, tracks_sha = seal["predictions"]["candidate"]
        with gzip.open(checked(folder / "candidate.json.gz", data_sha)) as f:
            plays = json.load(f)["plays"]
        tracks = checked(folder / "candidate.tracks.gz", tracks_sha)
        labels = json.loads(checked(job / "events.json", seal["labels"]["events.json"]).read_text())
        if (
            labels["config"]["seat"] != viewer
            or labels["config"]["version"] != rule
            or labels["video"]["format"][2] != 5
        ):
            raise ValueError("片单与规则不符")
        # Only select the wearer's previously sealed branch (as in baseline.md).
        events = labels["events"]
        lack = next(
            (e["code"] for e in events if e["action"] == "LACK" and e["seat"] == viewer), ""
        )
        snapshots = {
            (p["frame"], p["candidates"][lack].get("frame")): p["candidates"][lack] for p in plays
        }
        if len(snapshots) != len(plays):
            raise ValueError("封存候选时点重复")
        predicted = observe(plays, tracks, rule, lack)
        sweep_cases.extend(sweep_inputs(game, snapshots, rule, lack))
        answers = {}
        deadlines = {t["frame"] for t in game["turns"]}
        with checked(job / "frames.jsonl", seal["labels"]["frames.jsonl"]).open("rb") as f:
            for n, line in enumerate(f):
                if n in deadlines:
                    frame = json.loads(line)
                    if frame["frame"] != n:
                        raise ValueError("真值时点错位")
                    answers[n] = true_view(frame, events, viewer, rule, lack)

        for t in game["turns"]:
            a, deadline = t["candidate"], t["frame"]
            source, reported = a["source"], a["reported"]
            key = reported, source
            row = {
                "seed": game["seed"],
                "frame": deadline,
                "source": source,
                "reported": reported,
                "strict_ok": a["ok"],
                "status": a["status"],
                "blocked": a["blocked"],
                "pending": a["pending"],
                "gaps": a["gaps"],
                "timely_blocked": False,
            }
            if source is None or source > deadline:
                row.update(unbounded(a["status"]))
            else:
                d = snapshots[key]
                v = dict(d["raw"], rule=rule, missing=lack)
                matches = state_key(v) == state_key(answers[deadline])
                if matches != (a["status"] == "局面与时点吻合") or d["blocked"] != a["blocked"]:
                    raise ValueError(f"封存候选与评分不符 {key}")
                if d["blocked"]:
                    row.update(predicted[key], timely_blocked=True)
                else:
                    row.update(tier="undisputed")
                if row["tier"] in (EXACT, BEST):
                    row["audit"] = audit_agreement(row, answers[deadline], t["actual"])
            rows.append(row)

    a = summarize_a(rows)
    tick = time.perf_counter()
    stress = [dict(meta, **sweep(v)) for meta, v in sweep_cases]
    b = summarize_sweep(stress)
    sweep_seconds = time.perf_counter() - tick
    if (len(games), a["hands"], a["strict_ok"], a["timely_blocked"]) != (16, 81, 26, 36):
        raise ValueError("V21 常规分母漂移")
    if (
        b["hands"],
        b["valid"],
        b["best_changed_variants"],
        b["best_invariant_hands"],
        b["original_best_draws_changed_hands"],
    ) != (18, 482, 7, 14, 18):
        raise ValueError("单张压测未复现 baseline.md")
    return {
        "group": "A/regular",
        "policy": "B10",
        "strict_gain": 0,
        "regime_a": {
            "summary": a,
            "priority_order": ORDER,
            "review_queue": priority(rows),
            "rows": rows,
            "elapsed_seconds": round(tick - start, 3),
        },
        "regime_b": {"summary": b, "rows": stress, "elapsed_seconds": round(sweep_seconds, 3)},
    }


def report(data):
    a, b = data["regime_a"], data["regime_b"]
    s, t = a["summary"], b["summary"]

    def rate(key, tier):
        value = s[key + "_rate"]
        return f"{s[key]}/{s[tier]}（{value:.1%}）" if value is not None else "无样本"

    lines = [
        "# V22.3　B10 普通弃牌敏感度",
        "",
        (
            f"V21 已开分常规 16 盘 {s['hands']} 手。严格自动合格仍为 **{s['strict_ok']}/{s['hands']}**，"
            "旁路放行 0 手。所有统计仅供开发复核，未更改牌谱、暂停或页面。"
        ),
        "",
        "## 体制 A　封闭争议",
        "",
        (
            f"先在封存的本人规则与定缺分支上逐个处理可观察的暂停，再按出牌前末帧评分。"
            f"有按时候选且暂停 {s['timely_blocked']} 手，其中封闭 {s['bounded']} 手，"
            f"无法穷尽 {s['timely_unbounded']} 手。另有无候选、未定位和迟到共 "
            f"{s[UNKNOWN] - s['timely_unbounded']} 手，全组无法穷尽 {s[UNKNOWN]} 手。"
        ),
        "",
        "| 类别 | 手数 | 其中多局面 | 真值覆盖 | 误判率 | 潜在独有手数 |",
        "|---|---:|---:|---:|---:|---:|",
        (
            f"| Tier 1 全等 | {s[EXACT]} | {s['tier1_multi_view']} | {s['tier1_covered']} | "
            f"{rate('tier1_false_agreement', EXACT)} | {s['potential_tier1_gain']} |"
        ),
        (
            f"| Tier 2 仅首选一致 | {s[BEST]} | {s['tier2_multi_view']} | {s['tier2_covered']} | "
            f"{rate('tier2_false_best_agreement', BEST)} | {s['potential_tier2_gain']} |"
        ),
        "",
        (
            f"首选变化 {s['best_changed']} 手，合法集合变化 {s['legal_changed']} 手。"
            f"与严格合格重叠 {s['strict_overlap']} 手。潜在独有手数只计真值覆盖、结论核验通过且原先不合格的手，两档互斥，均不计入严格合格。"
        ),
        "",
        "### 观测范围与核验方法",
        "",
        (
            "- 从 candidate.tracks.gz 取证到 source 为止。座位争议要求连续两处顺序缺口指向同一落牌，且下一落牌前已有两座读数。"
            "3690766 的一条在第 416、423 帧分别读为本人、对家，没有把第 570 帧的记忆修订回填。四座遍历只做单测。"
        ),
        (
            "- 吃碰同时核对落牌、转区、接收牌组和本人两张贡献牌。座位疑点和来源疑点指向同一张已被取走的牌时，"
            "只剩一个 B10 局面，表中单列多局面数。3520337 中保留一万会超四张，按转区证据只扣一次。"
            "同窗的对家三万与既有副露同面，分别按独立河牌、重复观测计算，保留后出的同名牌。"
        ),
        "- 只穷举观测支持的局部 B10 字段争议。未证明完整动作史可达。未解开局、长间隔、未知离场或手牌、阶段不清均不推测漏牌数。",
        (
            "- 用截止帧本人手牌和四座牌河、副露标注独立重建真值，按事件为副露分组。保留座位、牌种、重数和组界，忽略排列。"
            "全部合法弃牌算完后才核对实打是否为首选。Tier 1 逐弃牌检查向听及进张牌种与未见数，Tier 2 允许进张变化，另核对首选和实打结论。"
        ),
        "",
        (
            f"`true_state_covered` 为 {s['true_state_covered']}/{s['audited']}，遗漏真实分支 {s['missing_true_branch']} 手。"
            f"真值进张在各分支范围内 {s['true_draws_within_bands']}/{s['audited']} 手。"
            f"跨分支最大进张总数差 {s['max_draw_delta']} 张。逐牌误差带、完整候选、真值及 B10 输出见 sensitivity.json。"
        ),
        "",
        (
            f"逐手误判汇总为 `tier1_false_agreement` {s['tier1_false_agreement']} 手、"
            f"`tier2_false_best_agreement` {s['tier2_false_best_agreement']} 手。"
            f"两档潜在独有手数为 `potential_tier1_gain` {s['potential_tier1_gain']} 手、"
            f"`potential_tier2_gain` {s['potential_tier2_gain']} 手。"
        ),
        "",
        "### 复核队列",
        "",
        "首选变化 → 合法动作变化 → 进张变化 → 完整一致。无法穷尽的手另列原因，不赋一致等级。",
        "",
        "| 盘号 / 截止帧 | 取证帧 | 争议 | 局面数 | 等级 | 真值首选 / 实打 | 最大进张差 | 覆盖 |",
        "|---|---:|---|---:|---|---|---:|---|",
    ]
    names = {
        "seat": "弃牌归属",
        "consumed_source": "吃碰来源已合并",
        "consumed_and_overlap": "来源与同面重复",
    }
    by_key = {(r["seed"], r["frame"]): r for r in a["rows"]}
    for item in a["review_queue"]:
        r = by_key[item["seed"], item["frame"]]
        check = r.get("audit")
        played = f"{check['true_output']['best']} / {check['actual']}" if check else "—"
        covered = ("是" if check["true_state_covered"] else "否") if check else "—"
        lines.append(
            f"| {r['seed']} / {r['frame']} | {r['source']} | {names[item['kind']]} | "
            f"{len(r['branches'])} | {r['tier']} | {played} | {r.get('max_draw_delta', '—')} | {covered} |"
        )
    lines.extend(
        [
            "",
            "无法穷尽按首个阻塞原因归类，每手只计一次。其余疑点保存在逐手记录中。",
            "",
            "| 无法穷尽的原因 | 手数 |",
            "|---|---:|",
            *(f"| {k} | {n} |" for k, n in s["unbounded_reasons"].items()),
            "",
            "## 体制 B　全 27 牌单张压测",
            "",
            (
                f"单独按 baseline.md 选取局面与时点吻合仍暂停的 {t['hands']} 手，在右家牌河依次加一张。"
                f"共 {t['attempted']} 次，{t['rejected']} 次超四张，{t['valid']} 个输入合法。"
                f"**{t['best_invariant_hands']}/{t['hands']} 手**所有有效扰动的首选都不变，"
                f"{t['best_changed_variants']} 个变体改变首选，分布在 {t['best_changed_hands']} 手。"
                f"长间隔 {t['long_gap_hands']} 手，其中 {t['long_gap_best_changed']} 手首选可变。"
            ),
            "",
            (
                f"原首选的进张明细在 {t['original_best_draws_changed_variants']} 个变体中改变，涉及 "
                f"{t['original_best_draws_changed_hands']}/{t['hands']} 手。按所有合法弃牌对照，"
                f"{t['variant_tiers'][EXACT]} 个变体全等，{t['variant_tiers'][BEST]} 个仅首选一致，"
                f"{t['variant_tiers']['legal_changed']} 个合法集合变化。单张压测没有验证真实漏牌或动作可达性，不能用于估计可放行数。"
            ),
            "",
            "| 盘号 / 截止帧 | 原首选 | 有效输入 | 加牌 → 新首选 | 原首选进张变化次数 |",
            "|---|---|---:|---|---:|",
        ]
    )
    for r in b["rows"]:
        changed = "、".join(f"{c} → {v}" for c, v in r["changed"].items()) or "—"
        lines.append(
            f"| {r['seed']} / {r['frame']} | {r['best']} | {r['valid']} | {changed} | "
            f"{r['original_best_draws_changed']} |"
        )
    lines.extend(
        [
            "",
            f"本机耗时，A 含读取、封存校验与评分 {a['elapsed_seconds']} 秒，B 遍历 {b['elapsed_seconds']} 秒。",
            "",
            "`.venv/bin/python -B brain/vision/tiles/decision_sensitivity.py --out build/v22/03-decision`",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    out = parser.parse_args().out
    data = run()
    markdown = report(data)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sensitivity.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / "report.md").write_text(markdown, encoding="utf-8")
    for key in ("regime_a", "regime_b"):
        print(key, json.dumps(data[key]["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
