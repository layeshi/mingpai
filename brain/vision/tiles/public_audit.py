"""Paired development audit. Only the grader sees studio events and identities."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
import json
import math
from pathlib import Path
import subprocess

from assessment import ROOT, read
from public_observer import transforms
from replay_score import score_observed, bag, side
from resume_blind import guard, verify, EVIDENCE
from resume_score import jobs, signals_for, score, totals

HOME = Path(__file__).resolve().parent
CACHE = ROOT / "build/v184/new"


def paired(old, new):
    if old.keys() != new.keys():
        raise ValueError("真实弃牌分母发生变化")
    net = Counter()
    added, lost = [], []
    for key in sorted(old):
        net[key[0]] += int(new[key]) - int(old[key])
        if new[key] != old[key]:
            (added if new[key] else lost).append(key)
    return dict(
        added=added,
        lost=lost,
        gained_games=sum(v > 0 for v in net.values()),
        without_best=sum(net.values()) - max(net.values(), default=0),
    )


def classify(d):
    if d["ok"]:
        return "合格"
    return "吻合仍暂停" if d["status"] == "局面与时点吻合" else d["status"]


def event_windows(events, viewer, plays):
    windows = []
    for index, e in enumerate(events):
        if e["action"] not in ("CHI", "PENG") or e["seat"] == viewer:
            continue
        start = math.ceil(e["end"] * 5)
        stop = next((n for n in plays if n >= start), None)
        if stop is not None:
            windows.append(
                dict(index=index, start=start, stop=stop, seat=side(e["seat"], viewer))
            )
    return windows


def call_results(job, game, packs):
    events = read(job / "plan.json")["events"]
    windows = event_windows(events, game["viewer"], [t["frame"] for t in game["turns"]])
    if not windows:
        return []
    path = job / "frames.jsonl"
    wanted = {w["start"] for w in windows}
    with path.open("rb") if path.is_file() else gzip.open(str(path) + ".gz") as frames:
        labels = {
            n: json.loads(line)["tiles"] for n, line in enumerate(frames) if n in wanted
        }
    for w in windows:
        event = events[w["index"]]
        need = Counter(labels[w["start"]][i]["code"] for i in event["tiles"])
        w["first"] = next(
            (
                i
                for i in range(w["start"], w["stop"] + 1)
                if any(
                    p["seat"] == w["seat"] and Counter(p["codes"]) >= need
                    for p in packs[i]
                )
            ),
            None,
        )
    return windows


def checked_inputs(history):
    path = EVIDENCE / ("dev-games.json.gz" if history else "blind-games.json.gz")
    with gzip.open(path) as f:
        archive = json.load(f)
    if not history:
        if (
            not verify(CACHE, guard(CACHE))
            == read(CACHE / "sealed-predictions.json")
            == read(EVIDENCE / "predictions.json")
        ):
            raise ValueError("收据不同")
        return [(g, None) for g in archive]
    old = {item[1]["wall"]: item for item in jobs()}
    return [(g, old[g["wall"]]) for g in archive]


def tracks(g, item):
    if item is not None:
        return signals_for(item)
    folder = CACHE / "sealed" / g["clip"]
    with gzip.open(folder / "v19.tracks.gz") as f:
        return f.read(), CACHE / g["batch"] / g["clip"]


def observations(raw, modes, changes=None):
    steps = transforms(modes)
    packed = bytearray()
    states, emitted, packs = [], [], []
    conflict = 0
    for n, line in enumerate(raw.splitlines()):
        row = json.loads(line)
        before = bag(row["memory"]["items"]) if steps and changes is not None else None
        for step in steps:
            row = step.step(row)
        m = row["memory"]
        items = m["items"]
        if (
            row["frame"] != n
            or row["t_ms"] != 200 * n
            or len({t["id"] for t in items}) != len(items)
            or any(t["frame"] > n or t["ms"] > row["t_ms"] for t in items)
        ):
            raise ValueError(f"观测错位、重复或使用未来帧 {n}")
        if (
            max(Counter(t["code"] for t in items if t.get("code")).values(), default=0)
            > 4
            and not m["conflict"]
        ):
            raise ValueError(f"同种牌超量未暂停 {n}")
        conflict += int(m["conflict"])
        states.append(bag(items))
        if before is not None and before != states[-1]:
            changes[n] = (before, states[-1])
        packs.append(m["packs"])
        for e in row["changes"]:
            if e["kind"] == "discard":
                emitted.append(dict(e, segment=row["segment"], t_ms=row["t_ms"]))
        if steps:
            packed.extend(
                json.dumps(row, allow_nan=False, separators=(",", ":")).encode() + b"\n"
            )
    return (bytes(packed) if steps else raw), states, emitted, packs, conflict


def verify_transfers(events, viewer, book):
    # Check even proposals that never produced a comparison. Physical identity
    # and the true seat enter only here, after both rule branches were saved.
    def valid(p, exit_event):
        stage = p["start"] if exit_event else p["actionFrame"]
        for i, e in enumerate(events):
            if not i or e["action"] not in (("HU",) if exit_event else ("CHI", "PENG")):
                continue
            source = events[i - 1]
            if (
                source["action"] != "PLAY"
                or source["code"] != p["code"]
                or side(source["seat"], viewer) != p["source"]
                or side(e["seat"], viewer) != p["seat"]
            ):
                continue
            if exit_event:
                return abs(e["time"] - stage / 5) <= 1.5
            if (
                source["tiles"][0] in e["tiles"]
                and abs(source["end"] - p["sourceFrame"] / 5) <= 1.5
                and e["time"] - 1.5 <= stage / 5 <= e["end"] + 1.5
            ):
                return True
        return False

    return [
        p
        for exit_event, key in ((False, "proofs"), (True, "turnovers"))
        for p in book[key]
        if not valid(p, exit_event)
    ]


def changed_positions(job, viewer, changes):
    result = Counter()
    if not changes:
        return {}
    file = job / "frames.jsonl"
    with file.open("rb") if file.is_file() else gzip.open(str(file) + ".gz") as frames:
        for i, line in enumerate(frames):
            if i not in changes:
                continue
            before, after = changes[i]
            actual = bag(
                dict(x, seat=side(x["seat"], viewer)) for x in json.loads(line)["tiles"]
            )
            removed = before - after
            added = after - before
            result.update(
                frames=1,
                removed=removed.total(),
                added=added.total(),
                lost_real=((before & actual) - after).total(),
                added_extra=((after - actual) - (before - actual)).total(),
                gained_exact=int(after == actual),
                lost_exact=int(before == actual),
            )
    assert result["frames"] == len(changes)
    return dict(result)


def grade(job, baseline, raw, modes, history):
    changes = {}
    data, states, emitted, packs, conflict = observations(raw, modes, changes)
    keys = ["control", "source"]
    books = json.loads(
        subprocess.check_output(
            ["node", HOME / "public_stream.cjs", ",".join(keys)], input=data
        )
    )
    # Only now may we open labels and select the recorded rule and lack suit.
    g = score(job, books)
    if baseline["wall"] != g["wall"] or baseline["seed"] != g["seed"]:
        raise ValueError("错误的封存牌局")
    g["positions"] = changed_positions(job, g["viewer"], changes)
    g.update(
        group=baseline["group"],
        calls=call_results(job, g, packs),
        conflict=conflict,
        metrics={},
    )
    for name, out in books.items():
        g[name]["proofs"] = out["proofs"]
        g[name]["turnovers"] = out["turnovers"]
        g[name]["unverified"] = verify_transfers(
            read(job / "plan.json")["events"], g["viewer"], out
        )
        if not history:
            rec = [{"frame": x["frame"], name: x[g["rule"]]} for x in out["records"]]
            inputs = ({name: states}, {name: conflict}, emitted, rec, out["plays"])
            g["metrics"][name] = score_observed(
                job, g["group"], False, inputs, (name,)
            )["stats"][name]
    base = "resume" if history else "joint"
    for t, b in zip(g["turns"], baseline["turns"], strict=True):
        if t["frame"] != b["frame"] or t["actual"] != b["actual"]:
            raise ValueError("分母错位")
        t["original"] = b[base]["ok"]
        if not modes and any(
            t["control"][k] != b[base][k]
            for k in ("ok", "wrong", "unsafe", "source", "status")
        ):
            raise ValueError(f"对照与封存结果不同 {g['seed']} {t['frame']}")
    return g


def summary(games):
    def rows(key):
        return {
            (g["seed"], t["frame"]): t[key]["ok"] if key != "original" else t[key]
            for g in games
            for t in g["turns"]
        }

    seats = {}
    for s in (1, 2, 3):
        calls = [c for g in games for c in g["calls"] if c["seat"] == s]
        seats[str(s)] = dict(
            total=len(calls),
            formed=sum(c["first"] is not None for c in calls),
            first_2s=sum(
                c["first"] is not None and c["first"] < c["start"] + 10 for c in calls
            ),
        )
    result = dict(conflict=sum(g["conflict"] for g in games), seats=seats)
    if any(g.get("positions") for g in games):
        changed = Counter()
        for g in games:
            changed.update(g.get("positions", {}))
        result["positions"] = dict(changed)
    for name in ("control", "source"):
        counters = Counter()
        for g in games:
            counters.update(g["metrics"].get(name, {}))
        result[name] = dict(
            totals(games, name),
            paired=paired(rows("original"), rows(name)),
            statuses=Counter(classify(t[name]) for g in games for t in g["turns"]),
            vision=dict(counters),
            pickups=sum(len(g[name]["proofs"]) for g in games),
            turnovers=sum(len(g[name]["turnovers"]) for g in games),
            unverified=[(g["seed"], p) for g in games for p in g[name]["unverified"]],
        )
    return result


def process(item, *, modes, history):
    import cv2

    cv2.setNumThreads(1)
    g, old = item
    raw, job = tracks(g, old)
    return grade(job, g, raw, modes, history)


def run(out, history=False, modes=(), workers=3):
    inputs = checked_inputs(history)
    games = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        evaluate = partial(process, modes=modes, history=history)
        for game in pool.map(evaluate, inputs):
            games.append(game)
            if len(games) % 10 == 0:
                print("scored", len(games), "/", len(inputs), flush=True)
    assert len(games) == len({g["wall"] for g in games}) == (130 if history else 20)
    report = {
        group: summary([g for g in games if g["group"] == group])
        for group in ("regular", "stress")
    }
    report.update(history=history, modes=sorted(modes))
    out.mkdir(parents=True, exist_ok=True)
    (out / "games.json.gz").write_bytes(
        gzip.compress(
            json.dumps(games, ensure_ascii=False, separators=(",", ":")).encode(),
            mtime=0,
        )
    )
    (out / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    for k in ("regular", "stress"):
        print(k, report[k]["seats"], report[k]["conflict"])
        for v in ("control", "source"):
            s = report[k][v]
            print(
                v,
                s["valid"],
                s["plays"],
                s["wrong"],
                s["unsafe"],
                s["changed_after_report"],
                s["paired"],
                s["statuses"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--history", action="store_true")
    parser.add_argument(
        "--enable", nargs="+", choices=["meld", "occupancy"], default=[]
    )
    parser.add_argument("--workers", type=int, default=3)
    a = parser.parse_args()
    run(a.out, a.history, set(a.enable), a.workers)
