"""Post-score diagnostics only. No writes to recognition inputs or sealed predictions."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

from assessment import check_meta, read, references, saved
from blind import digest
from discards import score_discards
from recovery_report import require
from round_metrics import side
from turn_blind import batch, verify


def rates(turns):
    return {
        "actual": len(turns),
        "v181": sum(t["v181_valid"] for t in turns),
        "v182": sum(t["v182_valid"] for t in turns),
    }


def audit(root, report):
    proof = read(report / "predictions.json")
    require(proof == verify(root, batch(root)), "先完整封存和计分，再诊断")
    result = []
    for game, receipt in zip(read(report / "games.json"), proof["pairs"], strict=True):
        clip, group = game["clip"], game["group"]
        job = root / group / clip
        file = root / "sealed/books" / (clip + ".json.gz")
        require(
            receipt["clip"] == clip and digest(file) == receipt["books"], "逐盘预测不符"
        )
        data = json.loads(gzip.decompress(file.read_bytes()))
        _, spec, events, wall, _ = check_meta(job)
        require(wall == game["wall"], "牌墙不符")
        viewer = game["viewer"]
        actual = [
            dict(e, seat=side(e["seat"], viewer))
            for e in references(job)
            if e["time"] <= (spec["frames"] - 1) / 5
            and (e["until"] <= spec["frames"] / 5 or e["seen"] >= 2)
        ]
        _, discards = score_discards(actual, data["emitted"])
        misses = [
            {
                "time": r["ref"]["time"],
                "seat": r["ref"]["seat"],
                "code": r["ref"]["code"],
                "visibility": r["visibility"],
                "outcome": r["outcome"],
            }
            for r in discards
            if "ref" in r and r["outcome"] != "correct"
        ]
        # Exact public actions confirmed only after the recipient's next play.
        actions = data["decisions"]["actions"]
        late = []
        for link in game["links"]:
            play = next(
                (
                    p
                    for p in actions
                    if p["type"] == "play"
                    and p["seat"] == link["seat"]
                    and p["frame"] > link["actionFrame"]
                ),
                None,
            )
            if play and play["frame"] < link["frame"]:
                late.append(
                    {
                        "seat": link["seat"],
                        "from": link["from"],
                        "take": link["actionFrame"],
                        "discard": play["frame"],
                        "effective": link["frame"],
                    }
                )
        turns = game["turns"]
        restored = Counter(f for t in turns for f in t["restored_by_confirmation"])
        sc = game["rule"] == "sc"
        results = {
            "seed": game["seed"],
            "rule": game["rule"],
            "slot": game["slot"],
            "group": group,
            "all": rates(turns),
            "manual_edits": game["manual_edits"],
            "after_win": {
                str(n): rates([t for t in turns if t["after_win"] == n])
                for n in range(3)
            }
            if sc
            else {},
            "changed": [
                {
                    "frame": t["frame"],
                    "prior": t["prior_blocked"],
                    "current": t["blocked"],
                    "prior_valid": t["v181_valid"],
                    "valid": t["v182_valid"],
                }
                for t in turns
                if t["v181_valid"] != t["v182_valid"]
            ],
            "confirmations": [
                {
                    "frame": c["frame"],
                    "seat": c["seat"],
                    "kind": c["kind"],
                    "restored": restored[c["frame"]],
                    "error": c.get("error", ""),
                }
                for c in data["decisions"]["checks"]
                if sc and any(t["frame"] >= c["frame"] for t in turns)
            ],
            "late_links": late,
            "misses": misses,
        }
        if group == "stress":
            # Match each prescribed glance to its actual public event.
            cfg = read(job / "plan.json")
            if cfg.get("glances"):
                start = cfg["glances"][0][0]
                event = next(
                    e
                    for e in events
                    if abs(e["time"] - start - (1 if game["slot"] == 6 else -0.65))
                    < 1e-4
                )
                who = side(event["seat"], viewer)
                results["target"] = {
                    "action": event["action"],
                    "seat": who,
                    "start": event["time"],
                    "end": event["end"],
                    "code": event.get("code"),
                }
                if game["slot"] == 6:
                    results["target"]["outcome"] = next(
                        r["outcome"]
                        for r in discards
                        if r.get("ref", {}).get("time") == event["end"]
                    )
                else:
                    results["target"]["book"] = [
                        {
                            k: e.get(k)
                            for k in ("frame", "type", "seat", "codes", "pack")
                        }
                        for e in actions
                        if e.get("seat") == who
                        and e["type"] in ("play", "set", "change")
                        and e["frame"] >= event["time"] * 5
                    ][:4]
        result.append(results)
    saved(report / "audit.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    audit(**vars(parser.parse_args()))
