"""Post-score check for landing retries, including throws accepted by an older gate."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from assessment import read, saved
from blind import digest, verify
from move_audit import witness
from stay_audit import delivery, tile


def inspect(job, pred, scores):
    receipt = verify(job / "video.mp4", pred)
    if (
        receipt.get("profile") != "v14"
        or receipt != read(scores / "receipt.json")
        or digest(scores / "report.json")
        != read(scores / "checksums.json")["results"]["report.json"]
    ):
        raise ValueError("结果与 V14 观察记录不匹配")
    report = read(scores / "report.json")
    outcomes = {
        (e["pred"]["frame"], e["pred"]["id"]): e["outcome"]
        for e in report["discards"]["rows"]
        if e.get("pred")
    }
    rows = []
    retries = []
    with (pred / "tracks.jsonl").open() as stream:
        for f, line in enumerate(stream):
            row = json.loads(line)
            if row["frame"] != f:
                raise ValueError("帧次错位")
            if row["reset"]:
                rows = [None] * f
            rows.append(row)
            for t in row["tiles"]:
                d = t.get("landing_retry")
                if not d:
                    continue
                old = witness(rows, d)
                held = tile(rows, d["held_frame"], d["id"])
                if not (
                    old.get("pending_landing")
                    and held["zone"] == "hand"
                    and held["seat"] == d["seat"] == t["seat"] == 0
                    and held["code"] == d["code"] == t["code"]
                    and d["id"] != t["id"]
                    and d["held_frame"] < d["frame"] < f - 1
                    and 180 <= row["t_ms"] - d["ms"] <= 1500
                    and not any(
                        c["kind"] == "discard"
                        for r in rows[d["frame"] : f]
                        for c in r["changes"]
                    )
                ):
                    raise ValueError("换号前没有未报出的本人手牌证据")
                event = next(
                    (
                        e
                        for e in row["changes"]
                        if e["kind"] == "discard" and e["id"] == t["id"]
                    ),
                    None,
                )
                if event:
                    delivery(rows, event)
                retries.append(
                    {
                        "seed": report["seed"],
                        "from_hand": d,
                        "frame": f,
                        "replacement": t["id"],
                        "basis": event.get("basis") if event else None,
                        "outcome": outcomes[f, t["id"]] if event else "withheld",
                    }
                )
    return retries


def run(jobs, predictions, scores, out):
    results = []
    for n in range(1, read(scores / "summary.json")["games"] + 1):
        folder = scores / str(n)
        clip = read(folder / "report.json")["clip"]
        results.extend(inspect(jobs / clip, predictions / clip, folder))
    saved(out, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("jobs", "predictions", "scores", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
