"""Re-score on delivery time and independently trace each inventory item to a named source."""

import argparse
import json
from collections import Counter, deque
from pathlib import Path
from statistics import median

from assessment import read, saved
from blind import digest
from discards import WINDOW, score_discards


def delay_stats(values):
    return {
        "count": len(values),
        "median_ms": median(values) if values else None,
        "max_ms": max(values, default=None),
        "values_ms": values,
    }


def delivery(report, rows):
    refs = [e["ref"] for e in report["discards"]["rows"] if "ref" in e]
    events = []
    delivered = []
    waits = []
    clock = {}
    for r in rows:
        for c in r["changes"]:
            if c["kind"] != "discard":
                continue
            if not (0 <= c["t_ms"] <= r["t_ms"] == c.get("reported_ms", r["t_ms"])):
                raise ValueError("实际报出时间与所在帧不符")
            clock[r["frame"]] = r["t_ms"]
            event = dict(c, frame=r["frame"], segment=r["segment"])
            events.append(event)
            waits.append(round(r["t_ms"] - c["t_ms"], 3))
            delivered.append(dict(event, t_ms=r["t_ms"]))
    check, original = score_discards(refs, events)
    if any(report["discards"]["counts"][k] != n for k, n in check.items()):
        raise ValueError("无法重现原始弃牌计数")
    actual, _ = score_discards(refs, delivered)
    lag = []
    late = []
    for e in original:
        if e["outcome"] != "correct" or e["visibility"] != "visible":
            continue
        pred = e["pred"]
        ms = clock[pred["frame"]]
        delta = round(ms - 1000 * e["ref"]["time"], 3)
        lag.append(delta)
        if abs(delta) > 1000 * WINDOW:
            late.append({"frame": pred["frame"], "ms": delta})
    return {
        "at_report": actual,
        "held": delay_stats(waits),
        "since_landing": delay_stats(lag),
        "outside_window": late,
    }


def pack_members(entry, registered):
    """Allow long retention only for an uninterrupted, registered exposed set."""
    for u in entry["updates"]:
        if u["kind"] not in ("pack_confirmed", "pack_upgraded", "pack_corrected"):
            continue
        n = u["pack"]
        prev = registered.get(n)
        if (
            u["frame"] != entry["frame"]
            or u["ms"] != entry["t_ms"]
            or (prev is None) != (u["kind"] == "pack_confirmed")
            or (prev and prev != (u["seat"], u["previous"]))
        ):
            raise ValueError("副露登记历史不连续")
        registered[n] = (u["seat"], u["codes"])
    groups = {g["pack"]: g for g in entry["packs"]}
    if len(groups) != len(entry["packs"]) or groups.keys() != registered.keys():
        raise ValueError("副露编号丢失或重复")
    members = {}
    for n, g in groups.items():
        if (
            registered[n] != (g["seat"], g["codes"])
            or len(g["codes"]) not in (3, 4)
            or not g["first_frame"] < g["frame"] <= entry["frame"]
            or g["ms"] > entry["t_ms"]
        ):
            raise ValueError("副露的座位、牌面或时间不符")
        for i, c in zip(g["ids"], g["codes"], strict=True):
            if i in members:
                raise ValueError("同一张牌进入两组副露")
            members[i] = (n, g["seat"], c)
    actual = {
        t["id"]: (t["pack"], t["seat"], t["code"])
        for t in entry["items"]
        if "pack" in t and t["zone"] == "meld"
    }
    if (
        members != actual
        or len({t["id"] for t in entry["items"]}) != len(entry["items"])
        or any("pack" in t and t["zone"] != "meld" for t in entry["items"])
    ):
        raise ValueError("副露与逐张来源不符")
    return members


def provenance(tracks, ledger, extended=False, durable=False):
    river = None
    if durable:
        from stay_proof import RiverProof

        river = RiverProof()

    # Check source existence directly, independently of the inventory algorithm.
    evidence = set()
    frames = deque()
    counts = Counter()
    crossings = {}
    previous = {}
    last_discard = None
    registered = {}
    retained = set()
    for line, entry in zip(tracks, ledger, strict=True):
        r = json.loads(line)
        if (entry["frame"], entry["segment"], entry["t_ms"]) != (
            r["frame"],
            r["segment"],
            r["t_ms"],
        ):
            raise ValueError("报表与逐帧预测不对齐")
        if r["reset"]:
            evidence.clear()
            frames.clear()
            crossings.clear()
            previous.clear()
            registered.clear()
            retained.clear()
            last_discard = None
        while frames and r["t_ms"] - frames[0][0] > 30000:
            evidence.difference_update(frames.popleft()[1])
        fresh = {
            (r["frame"], r["t_ms"], t["id"], t["zone"], t["seat"], t["code"])
            for t in r["tiles"]
            if t["code"]
            and t["surface"] == "face"
            and t["seat"] is not None
            and not t.get("event_uncertain")
            and not t.get("region_conflict")
            and (
                t["zone"] in ("river", "meld") or t["zone"] == "hand" and t["seat"] == 0
            )
        }
        frames.append((r["t_ms"], fresh))
        evidence.update(fresh)
        # An observed face may have moved to a new location. Check both
        # destination observations and the earlier named river evidence.
        meld = {
            t["id"]: t
            for t in r["tiles"]
            if t["surface"] == "face"
            and t["zone"] == "meld"
            and t["seat"] is not None
            and not t.get("event_uncertain")
            and not t.get("region_conflict")
            and not t.get("border")
            and t.get("state") not in ("private", "truncated", "carried")
        }
        for c in r.get("changes", []):
            if c["kind"] == "discard":
                last_discard = (c["id"], c["seat"], c["code"], r["t_ms"])
        for u in entry.get("updates", []):
            if u["kind"] != "river_to_meld":
                continue
            i = u["id"]
            if (
                not last_discard
                or last_discard[:3] != (i, u["source"], u["code"])
                or r["t_ms"] - last_discard[3] > 3000
                or (u["frame"], u["ms"]) != (r["frame"], r["t_ms"])
                or u["seat"] == u["source"]
                or any(
                    i not in frame
                    or frame[i]["seat"] != u["seat"]
                    or frame[i]["code"] not in (None, u["code"])
                    or frame[i]["zone_score"] < 0.78
                    or frame[i]["seat_score"] < 0.85
                    for frame in (previous, meld)
                )
                or not any(
                    a[0] == u["origin_frame"]
                    and a[2:] == (i, "river", u["source"], u["code"])
                    for a in evidence
                )
            ):
                raise ValueError("副露转移的弃牌、来源或连续落点不符")
            crossings[i] = u
            last_discard = None
            counts["transfers"] += 1
        previous = meld
        persistent = pack_members(entry, registered) if extended else {}
        anchored = river.step(r, entry) if river else {}
        current = set()
        for t in entry["items"]:
            zone = "hand" if t["zone"] == "hand" else "public"
            age = r["t_ms"] - t["ms"]
            origin = t["zone"], t["seat"]
            if "move" in t:
                m = t["move"]
                u = crossings.get(t["id"])
                if (
                    not u
                    or t["zone"] != "meld"
                    or (
                        t["code"],
                        t["seat"],
                        t["frame"],
                        m["source"],
                        m["frame"],
                        m["ms"],
                    )
                    != (
                        u["code"],
                        u["seat"],
                        u["origin_frame"],
                        u["source"],
                        u["frame"],
                        u["ms"],
                    )
                ):
                    raise ValueError("副露记录缺少对应的转移证据")
                origin = "river", m["source"]
                counts["carried_faces"] += 1
            source = (t["frame"], t["ms"], t["id"], *origin, t["code"])
            witness = (t.get("pack"), source)
            if t["id"] in persistent:
                current.add(witness)
            if t["id"] in anchored:
                counts["river_over_30s"] += 1
            elif age > 30000 and witness in retained and witness in current:
                counts["pack_over_30s"] += 1
            elif (
                not 0 <= age <= (20000 if zone == "hand" else 30000)
                or source not in evidence
            ):
                raise ValueError(f"无可核对的观测来源 #{r['frame']}")
            counts[zone] += 1
            counts[zone + "_stale"] += int(age > 0)
            counts[zone + "_max_ms"] = max(counts[zone + "_max_ms"], age)
        retained = current
        counts["frames"] += 1
        counts["reviews"] += len(r["reviews"])
        for note in r["reviews"]:
            counts[note["reason"]] += 1
    return counts


def audit(root, predictions):
    results = []
    for n in range(1, read(root / "summary.json")["games"] + 1):
        p = root / str(n)
        report = read(p / "report.json")
        receipt = read(p / "receipt.json")
        track = predictions / report["clip"] / "tracks.jsonl"
        if (
            digest(track) != receipt["output"]
            or digest(p / "ledger.jsonl")
            != read(p / "checksums.json")["results"]["ledger.jsonl"]
        ):
            raise ValueError("逐帧结果已更改")
        with (p / "ledger.jsonl").open() as fp:
            rows = [json.loads(s) for s in fp]
        result = {
            "seed": report["seed"],
            "profile": receipt.get("profile", "v06"),
            **delivery(report, rows),
        }
        if result["profile"] in ("v08", "v09", "v10", "v11", "v12", "v13", "v14"):
            with track.open() as fp:
                result["sources"] = provenance(
                    fp,
                    rows,
                    result["profile"] in ("v12", "v13", "v14"),
                    result["profile"] == "v14",
                )
        results.append(result)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scores", type=Path)
    cli.add_argument("predictions", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    saved(args.output, audit(args.scores, args.predictions))
