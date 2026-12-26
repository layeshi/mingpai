"""Find repeated missing or extra river and pack counts after paired scoring."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from assessment import read, saved
from blind import digest, verify
from round_metrics import bag, score_state, show, side
from version_report import pair


def inspect(job, pred, report):
    verify(job / "video.mp4", pred)
    check = {p["frame"]: p for p in report["state"]["positions"]}
    last = {}
    missing = defaultdict(list)
    extra = defaultdict(list)
    wrong = []
    with (
        (job / "frames.jsonl").open() as truth,
        (pred / "tracks.jsonl").open() as stream,
    ):
        for f, (a, b) in enumerate(zip(truth, stream, strict=True)):
            r = json.loads(b)
            if r["frame"] != f:
                raise ValueError("观察帧错位")
            if r["reset"]:
                last.clear()
            public = [t for t in r["memory"]["items"] if t["zone"] in ("river", "meld")]
            now = bag(public)
            for t in public:
                k = (t["zone"], t["seat"], t["code"])
                if (
                    k not in last
                    or last[k]["in_memory"] != f
                    or t["frame"] > last[k]["read"]
                ):
                    last[k] = {"in_memory": f, "read": t["frame"], "id": t["id"]}
            if f not in check:
                continue
            frame = json.loads(a)
            if frame["frame"] != f:
                raise ValueError("标注帧错位")
            expected = bag(
                [
                    dict(t, seat=side(t["seat"], report["viewer"]))
                    for t in frame["tiles"]
                    if t["zone"] in ("river", "meld")
                ]
            )
            scores = score_state(expected, now)
            for area in ("river", "meld"):
                if scores[area + "_exact"] != check[f]["counts"].get(
                    area + "_exact", 0
                ):
                    raise ValueError("与已发布分数不符")
            if scores["river_points"] and not scores["river_exact"]:
                wrong.append(f)
            for k, n in (expected - now).items():
                missing[k].append({"frame": f, "count": n, "last": last.get(k)})
            for k, n in (now - expected).items():
                extra[k].append({"frame": f, "count": n})

    def summarize(issues):
        return [
            {
                "zone": k[0],
                "seat": k[1],
                "code": k[2],
                "name": show(Counter({k: 1})),
                "points": len(v),
                "samples": v,
            }
            for k, v in sorted(issues.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        ]

    return {
        "seed": report["seed"],
        "wrong_river": wrong,
        "missing": summarize(missing),
        "extra": summarize(extra),
    }


def run(source, scores, out, v14=False):
    pair(scores, ("v13", "v14") if v14 else ("v12", "v13"))
    results = []
    for n in range(1, read(scores / "current/summary.json")["games"] + 1):
        folder = scores / "current" / str(n)
        report = read(folder / "report.json")
        job = source / "rounds" / report["clip"]
        pred = source / "current" / report["clip"]
        if read(pred / "receipt.json") != read(folder / "receipt.json") or any(
            digest(job / f) != sha
            for f, sha in read(folder / "checksums.json")["source"].items()
        ):
            raise ValueError("样本不对应")
        results.append(inspect(job, pred, report))
    saved(out, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "scores", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--v14", action="store_true")
    run(**vars(p.parse_args()))
