"""只读 V18.3 已开分录像。原始观测先重放再与标注核对，不给暂停项生成建议。"""

import argparse
import gzip
import json
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

dest = Path(__file__).resolve().parent
root = dest.parents[2]
sys.path.insert(0, str(root / "brain/vision/tiles"))
from assessment import check_meta, read
from continuity_archive import verify_rows
from continuity_score import CACHES
from recovery_report import checked
from replay_score import (
    TurnMemory,
    assess_lesson,
    bag,
    decisions,
    hand,
    match_plays,
    public,
    side,
)
from turn_score import BATCHES
from v182 import RiverEvidence

E = root / "brain/evidence/vision-continuity"
S = E / "safety/results"


def signals_for(item):
    b, g, _ts, cache = item
    clip = g["clip"]
    job = cache / g["group"] / clip
    profile = "v16" if b == "archive" else "v17" if b in BATCHES else "v182"
    src = (
        cache
        / "sealed"
        / ("current" if b in ("archive", "history") else profile)
        / clip
    )
    checked(job / "video.mp4", src, profile)
    with gzip.open(src / "tracks.jsonl.gz") as stream:
        if profile == "v182":
            signals = stream.read()
        else:
            turns, review = TurnMemory(), RiverEvidence()
            readings = verify_rows(stream) if profile == "v16" else stream
            signals = b"\n".join(
                json.dumps(
                    review.step(turns.step(json.loads(line))), separators=(",", ":")
                ).encode()
                for line in readings
            )
    return signals, job


def jobs():
    seen = set()
    for b, loc in dict(holdout="v183/revision", **CACHES, archive="v16").items():
        d = read(S / (b + ".json"))
        updates = {(x["seed"], x["frame"]): x for x in d["changes"]}
        games = read((E if b == "archive" else E / "revision") / b / "games.json")
        for g in games:
            assert g["wall"] not in seen
            seen.add(g["wall"])
            ts = []
            for t in g["turns"]:
                k = (g["seed"], t["frame"])
                if k in updates:
                    assert t == updates[k]["old"]
                    t = updates[k]["new"]
                ts.append(t)
            yield b, g, ts, root / "build" / loc
    assert len(seen) == 130


def predict(signals, variants):
    return json.loads(
        subprocess.check_output(
            ["node", dest / "resume_stream.cjs", ",".join(variants)], input=signals
        )
    )


def score(job, output, original=None):
    plan, spec, events, wall, full = check_meta(job)
    viewer = plan["config"]["seat"]
    rule = plan["config"]["rule"]
    fps = spec["format"][2]
    assert full and plan["record"]["version"] == rule + "-v1"
    missing = next(
        (e["code"] for e in events if e["action"] == "LACK" and e["seat"] == viewer), ""
    )
    real = decisions(events, viewer, fps)
    file = job / "frames.jsonl"
    want = {t["frame"] for t in real}
    with file.open("rb") if file.exists() else gzip.open(str(file) + ".gz") as frames:
        answers = {
            i: bag(
                dict(t, seat=side(t["seat"], viewer)) for t in json.loads(line)["tiles"]
            )
            for i, line in enumerate(frames)
            if i in want
        }
    result = {
        "seed": plan["config"]["seed"],
        "wall": wall,
        "rule": rule,
        "turns": [],
        "viewer": viewer,
        "clip": job.name,
    }
    if original is not None:
        assert wall == original[1]["wall"]
    for v, data in output.items():
        assert len(data["records"]) == spec["frames"]
        plays = data["plays"]
        matched = match_plays(real, plays)
        for i, t in enumerate(real):
            f = t["frame"]
            actual = answers[f]
            if i == len(result["turns"]):
                exited = (
                    sum(
                        e["action"] in ("HU", "SELF")
                        and e["seat"] != viewer
                        and e["end"] <= f / fps
                        for e in events
                    )
                    if rule == "sc"
                    else None
                )
                result["turns"].append(
                    {"frame": f, "actual": t["code"], "after_win": exited}
                )
            p = plays[matched[f]] if f in matched else None
            lesson = (
                assess_lesson(p, t, actual, missing) if p else {"blocked": "未定位"}
            )
            d = p["candidates"][missing] if p else {}
            rec = data["records"][f]
            assert rec["frame"] == f
            q = rec[rule]
            unsafe = not q["blocked"] and public(q) != actual - hand(actual)
            status = "无候选" if p else "未定位"
            if d.get("raw"):
                raw = d["raw"]
                cards = public(raw) + Counter(("hand", 0, c) for c in raw["hand"])
                status = (
                    "时点过晚"
                    if d["frame"] > f
                    else "局面不符"
                    if cards != actual
                    else "局面与时点吻合"
                )
            ok = lesson.get("wrong") == 0
            assert not ok or status == "局面与时点吻合"
            if v == "baseline" and original is not None:
                old = original[2][i]
                assert (
                    f,
                    t["code"],
                    ok,
                    lesson.get("source"),
                    lesson.get("reported"),
                    lesson["blocked"],
                    unsafe,
                ) == (
                    old["frame"],
                    old["actual"],
                    old["valid"],
                    old.get("source"),
                    old.get("reported"),
                    old["blocked"],
                    old["v183_unsafe"],
                ), (result["seed"], f, lesson, old)
            result["turns"][i][v] = {
                "ok": ok,
                "segment": p["segment"] if p else rec["segment"],
                "reported": lesson.get("reported"),
                "active": d.get("active", []),
                "differences": d.get("differences", 0),
                "unsafe": unsafe,
                "wrong": bool(lesson.get("wrong")),
                "source": d.get("frame"),
                "status": status,
                "blocked": lesson["blocked"],
                "pending": d.get("pending") or [],
                "gaps": d.get("gaps") or [],
                "origins": d.get("changes") or [],
            }
        extras = [
            assess_lesson(p, None, None, missing)
            for j, p in enumerate(plays)
            if j not in matched.values()
        ]
        if v == "baseline" and original is not None:
            assert len(extras) == len(original[1]["extras"]) and len(real) == len(
                original[2]
            )
        result[v] = {
            "extras": len(extras),
            "changed": data.get("changed", []),
            "wrong_extra": sum("best" in e for e in extras),
            "origins": data.get("origins", []),
            "landings": data.get("landings", []),
        }
    return result


def totals(games, v):
    rows = [r[v] for g in games for r in g["turns"]]

    def valid(g):
        return sum(r[v]["ok"] for r in g["turns"])

    def streak(g):
        best = n = 0
        for t in g["turns"]:
            n = 0 if t[v]["ok"] else n + 1
            best = max(best, n)
        return best

    return {
        "games": len(games),
        "plays": len(rows),
        "valid": sum(r["ok"] for r in rows),
        "wrong": sum(r["wrong"] for r in rows)
        + sum(g[v]["wrong_extra"] for g in games),
        "unsafe": sum(r["unsafe"] for r in rows),
        "extra": sum(g[v]["extras"] for g in games),
        "wrong_extra": sum(g[v]["wrong_extra"] for g in games),
        "changed_after_report": sum(len(g[v]["changed"]) for g in games),
        "after_win": {
            str(n): {
                "plays": len(rows_n),
                "valid": sum(r["ok"] for r in rows_n),
                "wrong": sum(r["wrong"] for r in rows_n),
                "unsafe": sum(r["unsafe"] for r in rows_n),
            }
            for n in range(3)
            if (
                rows_n := [
                    r[v] for g in games for r in g["turns"] if r["after_win"] == n
                ]
            )
        },
        "zero": sum(valid(g) == 0 for g in games),
        "full": sum(valid(g) == len(g["turns"]) for g in games),
        "longest": max(map(streak, games), default=0),
        "stopped": dict(Counter(r["status"] for r in rows if not r["ok"])),
    }


def first_gap(game, v):
    """Count one action once per segment while retaining every affected attempt."""
    actions = {}
    streak = longest = 0
    blocked = []
    for t in game["turns"]:
        item = t[v]
        if item["ok"]:
            streak = 0
            continue
        blocked.append(t["frame"])
        streak += 1
        longest = max(streak, longest)
        entries = [(key, frame, why) for key, frame, why in item["pending"]]
        entries.extend(
            (f"gap-{g['frame']}", g.get("start", g["frame"]), g["reason"])
            for g in item["gaps"]
        )
        for key, frame, why in entries:
            tag = (item["segment"], key, frame)
            record = actions.setdefault(
                tag,
                {
                    "segment": tag[0],
                    "key": key,
                    "start": frame,
                    "reason": why,
                    "affected": [],
                },
            )
            if t["frame"] not in record["affected"]:
                record["affected"].append(t["frame"])
    ordered = sorted(actions.values(), key=lambda a: (a["start"], a["key"]))
    return {
        "seed": game["seed"],
        "clip": game["clip"],
        "batch": game["batch"],
        "first": blocked[0] if blocked else None,
        "actions": ordered,
        "longest": longest,
        "blocked": blocked,
        "zero": len(blocked) == len(game["turns"]),
    }


def report(games, variants, out):
    assert len({r["wall"] for r in games}) == len(games)
    summary = {}
    for group in ["regular", "stress"]:
        part = [g for g in games if g["group"] == group]
        summary[group] = {v: totals(part, v) for v in variants}
        for v in variants:
            if v == "baseline":
                continue
            delta = [
                (g["seed"], r["frame"], int(r[v]["ok"]) - int(r["baseline"]["ok"]))
                for g in part
                for r in g["turns"]
                if r[v]["ok"] != r["baseline"]["ok"]
            ]
            by_game = Counter()
            for seed, f, d in delta:
                by_game[seed] += d
            summary[group][v].update(
                changes=delta,
                without_best=sum(by_game.values()) - max([0, *by_game.values()]),
            )
    details = {}
    for v in variants:
        details[v] = [first_gap(g, v) for g in games]
    (out / "stops.json").write_text(
        json.dumps(details, ensure_ascii=False, separators=(",", ":")) + "\n"
    )
    (out / "games.json").write_text(
        json.dumps(games, ensure_ascii=False, separators=(",", ":")) + "\n"
    )
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def run(out, ablate, workers):
    out.mkdir(exist_ok=True, parents=True)
    variants = ["baseline", "resume"] + (["origin", "order"] if ablate else [])

    def audit(item):
        signals, job = signals_for(item)
        output = predict(signals, variants)
        r = score(job, output, item)
        r.update(
            batch=item[0], group="stress" if item[1]["group"] == "stress" else "regular"
        )
        print(
            r["seed"],
            *[sum(t[v]["ok"] for t in r["turns"]) for v in variants],
            flush=True,
        )
        return r

    with ThreadPoolExecutor(max_workers=workers) as pool:
        games = list(pool.map(audit, jobs()))
    summary = report(games, variants, out)
    expected = summary["regular"]["baseline"]
    assert (
        expected["plays"],
        expected["valid"],
        expected["zero"],
        expected["full"],
    ) == (453, 243, 15, 27)
    assert expected["stopped"] == {
        "局面与时点吻合": 83,
        "局面不符": 49,
        "时点过晚": 2,
        "无候选": 57,
        "未定位": 19,
    }
    assert summary["stress"]["baseline"]["valid"] == 72


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--ablate", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
