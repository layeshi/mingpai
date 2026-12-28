"""V18.2 second build. Reuse the first opened sample only as development data."""

import argparse
import gzip
from pathlib import Path

from assessment import ROOT, read
from recovery_report import checked, require
from turn_score import predict, report, score

FIRST = ROOT / "brain/evidence/vision-turn-order/new"


def run(root, out):
    pairs = read(FIRST / "predictions.json")["pairs"]
    games = []
    for previous, pair in zip(read(FIRST / "games.json"), pairs, strict=True):
        clip = previous["clip"]
        group = previous["group"]
        job = root / group / clip
        require(pair["clip"] == clip, "首轮编号不符")
        for v in ("v18", "v182"):
            r = checked(job / "video.mp4", root / "sealed" / v / clip, v)
            require(
                r["input"] == pair["input"] and r["output"] == pair[v], "首轮观测不符"
            )
        with (
            gzip.open(root / "sealed/v18" / clip / "tracks.jsonl.gz") as source,
            gzip.open(root / "sealed/v182" / clip / "tracks.jsonl.gz") as current,
        ):
            signals = predict(source, current)
        g = score(job, group, signals)
        require(
            g["stats"]["v181"] == previous["stats"]["v181"]
            and g["wall"] == previous["wall"],
            "基线变化",
        )
        g["slot"] = previous["slot"]
        games.append(g)
    report(out, games)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
