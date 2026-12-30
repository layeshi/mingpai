"""V22.1 offline grader. All frame numbers are zero-based, at 5 fps.

For paired trials pass load_baseline(verify_inputs=True) and a list of
scored_game(...) to compare(v21, trial). Supply the trial's original video
digest in the scored branch. Filter both lists by cohort and group as needed.
Only replay_fixture's single-frame callback is a runtime boundary. Neither
graded games, the other arm of a pair nor answer metadata cross it.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ROOT / "brain/evidence/vision-public"
SEALED = ROOT / "build/v21/new/sealed"
SOURCES = {
    "A": ("holdout/games", "candidate"),
    "B": ("recent", "source"),
    "C": ("history", "source"),
}
MATCH = "局面与时点吻合"
PAUSED = "吻合仍暂停"
TIMELY = (MATCH, "局面不符")


def digest(path, *, compressed=False):
    with (gzip.open if compressed else open)(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as f:
        return json.load(f)


def checked_archive(path):
    if digest(path) != read(path.parent / "files.json")[path.name]:
        raise ValueError(f"封存摘要不符 {path.name}")
    return read(path)


def scored_game(game, cohort, branch):
    """Project a resume_score.score result after grading, without actual discards.

    A trial can add input_sha256, corrections (one graded correct: bool per
    applied revision) and prefix_checks (one result per required cut) to
    the branch. Unknown checks stay unknown. Transfer proofs without a
    verified origin are reported separately from actual false corrections.
    """
    b = game[branch]
    return {
        "cohort": cohort,
        "group": game["group"],
        "branch": branch,
        "batch": game.get("batch"),
        "seed": game["seed"],
        "clip": game["clip"],
        "wall": game["wall"],
        "rule": game["rule"].removesuffix("-v1") + "-v1",
        "viewer": game["viewer"],
        "turns": [dict(t[branch], frame=t["frame"]) for t in game["turns"]],
        "wrong_extra": b["wrong_extra"],
        "extras": b["extras"],
        "changed": b["changed"],
        "unverified": b.get("unverified", game.get("unverified", [])),
        "corrections": b.get("corrections", []),
        "prefix_checks": b.get("prefix_checks", []),
        "input_sha256": b.get("input_sha256"),
    }


def load_baseline(*, verify_inputs=False):
    """Archive-only scoring also works without local videos or track caches."""
    games = []
    for cohort, (name, branch) in SOURCES.items():
        archive = checked_archive(ARCHIVE / (name + ".json.gz"))
        games.extend(scored_game(g, cohort, branch) for g in archive)
    by_wall(games)
    if verify_inputs:
        inputs = input_manifest(games)
        for game in games:
            obs = inputs[game["wall"]]
            game.update(observations=obs, input_sha256=obs["input_sha256"])
    return games


def by_wall(games):
    result = {}
    for game in games:
        wall = game["wall"]
        if not wall or wall in result:
            raise ValueError(f"重复或缺失牌墙 {wall}")
        result[wall] = game
    return result


def issue_keys(t):
    seg = t["segment"]
    keys = {("pending", seg, key, start, reason) for key, start, reason in t["pending"]}
    keys.update(
        ("gap", seg, g["start"], g["frame"], g.get("expected"), g["reason"]) for g in t["gaps"]
    )
    return keys


def recovery(turns, i):
    """Distance in actual subsequent discards, including unlocated attempts."""
    remaining = len(turns) - i - 1
    distance = next((j - i for j in range(i + 1, len(turns)) if turns[j]["ok"]), None)
    return {
        "followup_turns": remaining,
        "recovery_distance": distance,
        "next_turn_recovered": distance == 1,
        "within_3_recovered": distance is not None and distance <= 3,
        "never_recovered": remaining > 0 and distance is None,
        "no_followup_opportunity": remaining == 0,
        "insufficient_3": remaining < 3 and distance is None,
    }


def audit_turns(game):
    """One row per deadline. First issue is per wall, new keys per segment."""
    turns = sorted(game["turns"], key=lambda t: t["frame"])
    rows, seen = [], set()
    first = None
    for i, t in enumerate(turns):
        f = t["frame"]
        if i and turns[i - 1]["frame"] == f:
            raise ValueError(f"重复弃牌截止 {game['wall']} {f}")
        if t["ok"] and (
            t["wrong"]
            or t["status"] != MATCH
            or t["blocked"]
            or t["source"] is None
            or t["reported"] is None
            or not 0 <= t["source"] <= min(f, t["reported"])
        ):
            raise ValueError(f"不合格的比较被标为合格 {game['wall']} {f}")
        status = "合格" if t["ok"] else PAUSED if t["status"] == MATCH else t["status"]
        if first is None and not t["ok"] and t["status"] in TIMELY:
            first = f
        keys = issue_keys(t)
        ordered = sorted(keys, key=lambda k: (k[3] if k[0] == "pending" else k[2], str(k)))
        row = {
            "cohort": game["cohort"],
            "group": game["group"],
            "rule": game["rule"],
            "wall": game["wall"],
            "seed": game["seed"],
            "clip": game["clip"],
            "branch": game["branch"],
            "viewer": game["viewer"],
            "segment": t["segment"],
            "frame": f,
            "source": t["source"],
            "reported": t["reported"],
            "auto_ok": t["ok"],
            "first_gap": status,
            "blocked": t["blocked"],
            "first_issue": f == first,
            "first_gap_key": ordered[0] if keys else None,
            "pending_keys": [k for k in ordered if k[0] == "pending"],
            "gap_keys": [k for k in ordered if k[0] == "gap"],
            "new_issue_keys": [k for k in ordered if k not in seen],
            "wrong_or_late": t["wrong"],
            "unpaused_public_error": t["unsafe"],
        }
        seen.update(keys)
        if not t["ok"]:
            row.update(recovery(turns, i))
        if status == PAUSED and i + 1 < len(turns):
            following = turns[i + 1]
            row["next_timely"] = following["status"] in TIMELY
            if row["next_timely"]:
                row["same_issue"] = bool(keys & issue_keys(following))
        rows.append(row)
    return rows


def prefix_invariance_check(full, truncated, alternate):
    """Compare sealed per-frame inputs and outputs, never run on future frames.

    Each record contains frame, input_sha256 and emitted (outputs so far
    or their digest). Run at both evidence and first-report cuts. None means
    no usable proof, including a replay with no distinct suffix.
    """
    n = len(truncated)
    if not n or min(len(full), len(alternate)) <= n:
        return None
    for stream in (full, truncated, alternate):
        if any(
            not r.get("input_sha256") or "emitted" not in r or r["frame"] != stream[0]["frame"] + i
            for i, r in enumerate(stream)
        ):
            return None
    if full[:n] != truncated or alternate[:n] != truncated:
        return False
    if [r["input_sha256"] for r in full[n:]] == [r["input_sha256"] for r in alternate[n:]]:
        return None
    return True


def recovery_summary(records):
    counts = Counter(r["recovery_distance"] for r in records if r["recovery_distance"])
    return dict(
        anchors=len(records),
        distances=dict(sorted(counts.items())),
        **{
            k: sum(r[k] for r in records)
            for k in (
                "avoided",
                "next_turn_recovered",
                "within_3_recovered",
                "never_recovered",
                "no_followup_opportunity",
                "insufficient_3",
            )
        },
    )


def anchor(rows, candidate):
    for i, r in enumerate(rows):
        if r["first_issue"]:
            return dict(frame=r["frame"], avoided=candidate[i]["ok"], **recovery(candidate, i))
    return None


def clusters(rows):
    """Overlapping diagnostic counts. Never add them to compute a gain."""
    actions = {}
    for r in rows:
        keys = r["pending_keys"] + r["gap_keys"]
        for key in keys:
            item = actions.setdefault(key, {"key": key, "affected": [], "sole": []})
            item["affected"].append(r["frame"])
            if len(keys) == 1:
                item["sole"].append(r["frame"])
    return list(actions.values())


def compare(v21, candidate):
    """Strict matched counts. Avoidance and later success use the same fixed anchors.

    A successfully avoided start can also have a successful next discard.
    The subsequent distances always start at one, never at the anchor itself.
    """
    old, new = by_wall(v21), by_wall(candidate)
    if old.keys() != new.keys():
        raise ValueError("牌墙集合不一致")
    details, added, lost = {}, [], []
    fixed, own, paused, checks = [], [], [], []
    statuses = Counter()
    wrong = unsafe = false_corrections = extra = changed = unverified = 0
    for wall, a in old.items():
        b = new[wall]
        if any(a[k] != b[k] for k in ("cohort", "group", "rule", "viewer", "clip")):
            raise ValueError(f"对照组别、规则、视角或片段不一致 {wall}")
        if a.get("input_sha256") != b.get("input_sha256"):
            raise ValueError(f"原片不一致 {wall}")
        before, after = audit_turns(a), audit_turns(b)
        if [r["frame"] for r in before] != [r["frame"] for r in after]:
            raise ValueError(f"本人弃牌分母不一致 {wall}")
        turns = sorted(b["turns"], key=lambda t: t["frame"])
        ref, trial = anchor(before, turns), anchor(after, turns)
        if ref:
            fixed.append(ref)
        if trial:
            own.append(trial)
        net = 0
        for x, y in zip(before, after, strict=True):
            statuses[y["first_gap"]] += 1
            if "next_timely" in y:
                paused.append(y)
            if x["auto_ok"] != y["auto_ok"]:
                (added if y["auto_ok"] else lost).append([wall, y["frame"]])
                net += 1 if y["auto_ok"] else -1
            wrong += y["wrong_or_late"]
            unsafe += y["unpaused_public_error"]
        wrong += b["wrong_extra"]
        extra += b["extras"]
        changed += len(b["changed"])
        unverified += len(b.get("unverified", []))
        for revision in b["corrections"]:
            if not isinstance(revision.get("correct"), bool):
                raise TypeError("更正缺少独立评分")
            false_corrections += not revision["correct"]
        checks.extend(b.get("prefix_checks") or [None])
        details[wall] = {
            "turns": len(after),
            "auto_ok": sum(r["auto_ok"] for r in after),
            "delta_vs_v21": net,
            "first_blocked": next((r["frame"] for r in after if not r["auto_ok"]), None),
            "v21_first_issue": ref and ref["frame"],
            "first_issue": trial and trial["frame"],
            "recovery_after_v21_first_issue": ref,
            "recovery_after_own_first_issue": trial,
            "issues": clusters(after),
        }
    delta = len(added) - len(lost)
    gains = [d["delta_vs_v21"] for d in details.values() if d["delta_vs_v21"] > 0]
    prefix_result = None
    if False in checks:
        prefix_result = False
    elif checks and all(c is True for c in checks):
        prefix_result = True
    return {
        "games": len(new),
        "turns": statuses.total(),
        "auto_ok": statuses["合格"],
        "delta_vs_v21": delta,
        "helped_games": len(gains),
        "drop_best_game_delta": delta - max(gains, default=0),
        "added_turns": added,
        "lost_v21_turns": lost,
        "first_gap_counts": dict(statuses),
        "recovery_after_v21_first_issue": recovery_summary(fixed),
        "recovery_after_own_first_issue": recovery_summary(own),
        "paused_followups": {
            "games": len({r["wall"] for r in paused}),
            "pairs": len(paused),
            "next_turn_recovered": sum(r["next_turn_recovered"] for r in paused),
            "within_3_recovered": sum(r["within_3_recovered"] for r in paused),
            "never_recovered": sum(r["never_recovered"] for r in paused),
            "insufficient_3": sum(r["insufficient_3"] for r in paused),
            "timely": sum(r["next_timely"] for r in paused),
            "same_issue": sum(r.get("same_issue", False) for r in paused),
            "no_followup_opportunity": statuses[PAUSED] - len(paused),
        },
        "wrong_or_late": wrong,
        "unpaused_public_error": unsafe,
        "false_correction": false_corrections,
        "extras": extra,
        "changed_after_report": changed,
        "unverified_transfers": unverified,
        "prefix_invariance_check": prefix_result,
        "by_wall": details,
    }


def baseline_report(games):
    """Keep specialty samples separate even for the inventory totals."""
    index = by_wall(games)
    walls = {}

    def summarize(subset):
        result = {}
        for group in ("regular", "stress"):
            part = [g for g in subset if g["group"] == group]
            stats = compare(part, part)
            walls.update(stats.pop("by_wall"))
            result[group] = stats
        return result

    groups = {c: summarize([g for g in games if g["cohort"] == c]) for c in SOURCES}
    totals = summarize(games)
    for wall, detail in walls.items():
        g = index[wall]
        detail.update(
            {k: g[k] for k in ("cohort", "group", "rule", "clip", "viewer", "seed", "branch")}
        )
        detail["deadlines"] = sorted(t["frame"] for t in g["turns"])
        if "observations" in g:
            detail["observations"] = g["observations"]
    return {
        "unique_walls": len(index),
        "turns": sum(s["turns"] for s in totals.values()),
        "groups": groups,
        "totals": totals,
        "by_wall": walls,
    }


# Only these public observation fields survive projection. IDs are tracker
# outputs, never studio identities. A missing observation is not an empty river.
ITEM = ("id", "zone", "code", "seat", "frame", "ms")
PACK = ("pack", "seat", "codes", "ids", "first_frame", "frame", "ms")
FACES = {s + str(n) for s in "WBT" for n in range(1, 10)}


def public_snapshot(row):
    m = row["memory"]
    return {
        "frame": row["frame"],
        "t_ms": row["t_ms"],
        "segment": row["segment"],
        "memory": {
            "items": [
                {k: t[k] for k in ITEM} for t in m["items"] if t["zone"] in ("river", "meld")
            ],
            "packs": [{k: p[k] for k in PACK} for p in m["packs"]],
        },
    }


def valid_observation(obj, fields, frame):
    if set(obj) != set(fields):
        return False
    if (
        type(obj["frame"]) is not int
        or not 0 <= obj["frame"] <= frame
        or obj["ms"] != obj["frame"] * 200
        or type(obj["seat"]) is not int
        or obj["seat"] not in range(4)
    ):
        return False
    if fields == ITEM:
        return (
            type(obj["id"]) is int
            and obj["zone"] in ("river", "meld")
            and isinstance(obj["code"], str)
            and obj["code"] in FACES
        )
    return (
        type(obj["pack"]) is int
        and type(obj["first_frame"]) is int
        and 0 <= obj["first_frame"] <= obj["frame"]
        and isinstance(obj["ids"], list)
        and isinstance(obj["codes"], list)
        and len(obj["ids"]) == len(obj["codes"]) in (3, 4)
        and all(type(i) is int for i in obj["ids"])
        and all(isinstance(c, str) and c in FACES for c in obj["codes"])
    )


def replay_fixture(frames, step):
    """Feed exactly one anonymous arm to a fresh consumer, one observation at a time."""
    last = -1
    for row in frames:
        f = row["frame"]
        if (
            set(row) != {"frame", "t_ms", "segment", "memory"}
            or type(row["segment"]) is not int
            or type(f) is not int
            or f <= last
            or row["t_ms"] != f * 200
        ):
            raise ValueError("非法观测字段或时间")
        m = row["memory"]
        if m is not None:
            if set(m) != {"items", "packs"}:
                raise ValueError("非公开观测字段")
            for name, fields in (("items", ITEM), ("packs", PACK)):
                if not isinstance(m[name], list) or not all(
                    valid_observation(obj, fields, f) for obj in m[name]
                ):
                    raise ValueError("观测含额外字段或未来证据")
        step(deepcopy(row))
        last = f


def grade_fixture(pair, arm, revisions, *, detected_at=None, unknown=False, scored_turns=()):
    """Offline only. Revisions are (effective frame, target frame, public memory).

    A subsequent clean observation alone cannot repair an earlier snapshot.
    Only independently graded turns from this arm can demonstrate recovery.
    """
    frames = {r["frame"]: r["memory"] for r in pair["control"]}
    if arm not in ("control", "variant") or (detected_at is not None and detected_at not in frames):
        raise ValueError("造错分支或疑点时间无效")
    answer = pair["answer"]
    repairable = arm == "variant" and answer["expected"] == "repair"
    repaired, errors = [], 0
    for when, target, memory in revisions:
        if (
            repairable
            and when in frames
            and target == answer["frame"]
            and when >= target
            and memory == frames[target]
        ):
            repaired.append(when)
        else:
            errors += 1
    first = min(repaired, default=None)
    eligible = [
        t["frame"]
        for t in scored_turns
        if first is not None and t["ok"] and first <= t["source"] <= t["frame"]
    ]
    return {
        "detected_at": detected_at,
        "first_repair": first,
        "unknown": unknown,
        "false_correction": errors,
        "first_auto_ok": min(eligible, default=None),
    }


def windows(path):
    """First confirmed discard, first linked pack and first explicit take.

    Select by observation order alone. Store sparse snapshots, not fills for
    intervening frames. Never look up a discard deadline or a labelled action.
    """
    rows, transfers, result = [], {}, {}
    discard = None
    highest_track = 0
    with gzip.open(path) as stream:
        for n, line in enumerate(stream):
            row = json.loads(line)
            if row["frame"] != n or row["t_ms"] != 200 * n:
                raise ValueError("非连续轨迹")
            if row["reset"]:
                transfers.clear()
            rows.append(public_snapshot(row))
            if discard is None:
                discard = next(
                    ((n, e["id"]) for e in row["changes"] if e["kind"] == "discard"), None
                )
            if discard is None or n <= discard[0] + 2:
                highest_track = max(highest_track, max((t["id"] for t in row["tiles"]), default=0))
            updates = row["memory"]["updates"]
            for e in updates:
                if e["kind"] == "river_to_meld":
                    transfers[e["id"]] = e["origin_frame"]
                elif e["kind"] == "pack_confirmed":
                    origins = [transfers[i] for i in e["ids"] if i in transfers]
                    if len(origins) == 1:
                        result.setdefault("pack", (origins[0], n, e["pack"]))
                elif e["kind"] == "river_taken" and any(
                    p["kind"] == "pack_confirmed" and p["pack"] == e["pack"] for p in updates
                ):
                    origin = e["origin"]
                    result.setdefault("take", (origin["frame"], n, origin["id"]))
            if "take" in result and n > result["take"][1]:
                break
    if discard:
        start, tid = discard
        sample = rows[start : start + 3]
        if len(sample) == 3 and all(
            any(
                t["id"] == tid and t["zone"] == "river" and t["frame"] == r["frame"]
                for t in r["memory"]["items"]
            )
            for r in sample
        ):
            result["discard"] = start, start + 1, tid
    choices = {}
    for name, (start, at, target) in result.items():
        if 0 <= start < at < len(rows) - 1 and rows[start]["segment"] == rows[at + 1]["segment"]:
            choices[name] = ([rows[start], rows[at], rows[at + 1]], target, highest_track + 1)
    return choices


def make_pair(game, window, kind):
    control, target, fresh_track = window
    variant = deepcopy(control)
    at = 2 if kind == "track_switch" else 1
    m = variant[at]["memory"]
    if kind in ("seat_swap", "track_switch"):
        (item,) = [t for t in m["items"] if t["id"] == target]
        if kind == "seat_swap":
            item["seat"] = (item["seat"] + 1) % 4
        else:
            item["id"] = fresh_track
    elif kind == "retained_discard":
        (origin,) = [t for t in variant[0]["memory"]["items"] if t["id"] == target]
        if origin["zone"] != "river" or any(t["id"] == target for t in m["items"]):
            raise ValueError("被取弃牌不唯一")
        m["items"].append(deepcopy(origin))
    elif kind == "missed_pack":
        (pack,) = [p for p in m["packs"] if p["pack"] == target]
        m["packs"].remove(pack)
    elif kind == "occluded":
        for r in variant[1:]:
            r["memory"] = None
    elif kind != "clean":
        raise ValueError(kind)
    answer = {
        "wall": game["wall"],
        "clip": game["clip"],
        "kind": kind,
        "frame": None if kind == "clean" else variant[at]["frame"],
        "target": None if kind == "clean" else target,
        "expected": {"occluded": "unknown", "clean": "unchanged"}.get(kind, "repair"),
    }
    return {"control": control, "variant": variant, "answer": answer}


def fault_pairs(games):
    """Three walls per case. Reserve scarce explicit take events first."""
    receipts = {r["clip"]: r for r in checked_archive(ARCHIVE / "holdout/predictions.json")}
    choices = {}
    for g in sorted(games, key=lambda x: x["clip"]):
        if g["cohort"] != "A":
            continue
        path = SEALED / g["clip"] / "candidate.tracks.gz"
        if not path.exists():
            continue
        if digest(path) != receipts[g["clip"]]["predictions"]["candidate"][1]:
            raise ValueError(f"候选轨迹摘要不符 {g['clip']}")
        choices[g["wall"]] = g, windows(path)

    pairs = []
    for source, kind in (
        ("take", "retained_discard"),
        ("discard", "seat_swap"),
        ("discard", "track_switch"),
        ("discard", "clean"),
        ("pack", "missed_pack"),
        ("pack", "occluded"),
    ):
        walls = [wall for wall, (_, events) in choices.items() if source in events][:3]
        if len(walls) != 3:
            raise ValueError(f"缺少封存观测 {kind}")
        for wall in walls:
            g, events = choices.pop(wall)
            pairs.append(make_pair(g, events[source], kind))
    return pairs


def verify_controls(pairs, games):
    """Scorer only, after selection. Reject an inaccurate control, never reselect."""
    index = by_wall(games)
    receipts = {r["clip"]: r for r in checked_archive(ARCHIVE / "holdout/predictions.json")}
    for pair in pairs:
        g = index[pair["answer"]["wall"]]
        frames = {r["frame"]: r["memory"] for r in pair["control"]}
        path = SEALED.parent / g["batch"] / g["clip"] / "frames.jsonl"
        if digest(path) != receipts[g["clip"]]["labels"][path.name]:
            raise ValueError("评分标注与封存摘要不符")
        with path.open("rb") as f:
            for n, line in enumerate(f):
                if n not in frames:
                    continue
                truth = Counter(
                    (t["zone"], (t["seat"] - g["viewer"]) % 4, t["code"])
                    for t in json.loads(line)["tiles"]
                    if t["zone"] in ("river", "meld")
                )
                m = frames.pop(n)
                items = Counter((t["zone"], t["seat"], t["code"]) for t in m["items"])
                packs = Counter(("meld", p["seat"], c) for p in m["packs"] for c in p["codes"])
                if items != truth or packs != Counter(
                    {k: v for k, v in truth.items() if k[0] == "meld"}
                ):
                    raise ValueError(f"公开牌对照不准确 {g['clip']} {n}")
                if not frames:
                    break
        if frames:
            raise ValueError("对照缺少同期标注")


def input_receipt(video, tracks, receipt, profile, *, archived=None):
    """Check upstream bytes only. Legacy track hashes were over decompressed JSONL."""
    data = {
        "profile": profile,
        "path": str(tracks.relative_to(ROOT)),
        "verified": None,
        "input_sha256": None,
        "tracks_sha256": None,
    }
    missing = [p.name for p in (video, tracks, receipt) if not p.is_file()]
    if missing:
        return dict(data, missing=missing)
    local = read(receipt)
    if archived is not None:
        if local != archived:
            raise ValueError(f"预测收据不一致 {receipt}")
        outputs = local["predictions"]
        expected = outputs["candidate"][1] if profile == "candidate" else outputs["v19.tracks.gz"]
    else:
        if local["profile"] != profile:
            raise ValueError(f"历史观测版本不符 {receipt}")
        expected = local["output"]
    if digest(video) != local["input"] or digest(tracks, compressed=archived is None) != expected:
        raise ValueError(f"原片或观测不符 {tracks}")
    return dict(
        data,
        verified=True,
        input_sha256=local["input"],
        tracks_sha256=expected,
        hash_scope="jsonl" if archived is None else "gzip",
    )


def input_manifest(games):
    """Resolve the same upstream recordings as public_audit.tracks, without inference."""
    if __package__:
        from .resume_score import BATCHES, jobs
    else:
        from resume_score import BATCHES, jobs

    walls = by_wall(games)
    inputs = {}
    joint = ARCHIVE.parent / "vision-joint"
    for cohort, root, profile, selection, receipts in (
        (
            "A",
            SEALED.parent,
            "candidate",
            checked_archive(ARCHIVE / "holdout/selection.json"),
            checked_archive(ARCHIVE / "holdout/predictions.json"),
        ),
        (
            "B",
            ROOT / "build/v184/new",
            "v19",
            read(joint / "selection.json"),
            read(joint / "predictions.json")["pairs"],
        ),
    ):
        records = {r["clip"]: r for r in receipts}
        for entry in selection:
            wall, clip = entry["wall"], entry["clip"]
            g = walls[wall]
            if g["cohort"] != cohort or g["clip"] != clip:
                raise ValueError("封存片单错位")
            folder = root / "sealed" / clip
            inputs[wall] = input_receipt(
                root / entry["group"] / clip / "video.mp4",
                folder / f"{profile}.tracks.gz",
                folder / "receipt.json",
                profile,
                archived=records[clip],
            )
    for batch, g, _, cache in jobs():
        wall, clip = g["wall"], g["clip"]
        if walls[wall]["cohort"] != "C" or walls[wall]["clip"] != clip:
            raise ValueError("历史片单错位")
        profile = "v16" if batch == "archive" else "v17" if batch in BATCHES else "v182"
        sub = "current" if batch in ("archive", "history") else profile
        folder = cache / "sealed" / sub / clip
        inputs[wall] = input_receipt(
            cache / g["group"] / clip / "video.mp4",
            folder / "tracks.jsonl.gz",
            folder / "receipt.json",
            profile,
        )
    if inputs.keys() != walls.keys():
        raise ValueError("前方输入清单不完整")
    return inputs


def write_turns(path, games):
    rows = [r for game in games for r in audit_turns(game)]
    fields = dict.fromkeys(k for row in rows for k in row)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v, ensure_ascii=False, separators=(",", ":"))
                    if isinstance(v, (list, tuple))
                    else v
                    for k, v in row.items()
                }
            )


def run(out):
    games = load_baseline(verify_inputs=True)
    report = baseline_report(games)
    report["verified_inputs"] = sum(g["observations"]["verified"] is True for g in games)
    report["archives"] = {
        c: {
            "file": name + ".json.gz",
            "branch": branch,
            "sha256": digest(ARCHIVE / (name + ".json.gz")),
        }
        for c, (name, branch) in SOURCES.items()
    }
    pairs = fault_pairs(games)
    verify_controls(pairs, games)
    counts = Counter(p["answer"]["kind"] for p in pairs)
    out.mkdir(parents=True, exist_ok=True)
    write_turns(out / "turns.csv", games)
    (out / "baseline.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    (out / "fault-pairs.json").write_text(
        json.dumps(pairs, ensure_ascii=False, separators=(",", ":")) + "\n"
    )
    print(
        f"{report['unique_walls']} walls, {report['turns']} turns, "
        f"{report['verified_inputs']} verified inputs"
    )
    for name, part in [*report["groups"].items(), ("total", report["totals"])]:
        regular, stress = part["regular"], part["stress"]
        p = regular["paused_followups"]
        print(
            name,
            f"regular {regular['auto_ok']}/{regular['turns']}",
            f"stress {stress['auto_ok']}/{stress['turns']}",
            f"next {p['next_turn_recovered']}/{p['pairs']} ({p['games']} games)",
            f"same issue {p['same_issue']}/{p['timely']}",
        )
    print(len(pairs), "separate fixture pairs", dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build/v22/01-baseline")
    run(parser.parse_args().out)
