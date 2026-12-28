"""Compare the safety build with the frozen revision on opened recordings only."""

import argparse
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory

from assessment import ROOT, read, saved
from continuity_archive import historical
from continuity_blind import STUDY, verify
from continuity_score import CACHES, predict, regression, report, score
from recovery_report import Study, guard, require

SAFETY = Study(STUDY.sources.parent / "safety", "v182", "v183", 285)


def rerun(batch, out):
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / batch
        if batch in CACHES:
            regression(batch, dest)
        elif batch == "archive":
            historical(ROOT / "build/v16", dest, SAFETY)
        else:
            root = ROOT / "build/v183/revision"
            rows = read(STUDY.sources / "selection.json")
            require(
                verify(root, rows) == read(STUDY.sources / "holdout/predictions.json"),
                "修订轮封存输入变化",
            )
            games = []
            for r in rows:
                clip, group = r["clip"], r["group"]
                with gzip.open(root / "sealed/v182" / clip / "tracks.jsonl.gz") as f:
                    data = predict(f)
                games.append(score(root / group / clip, group, data))
            report(dest, games)
        before = (
            STUDY.sources.parent / batch
            if batch == "archive"
            else STUDY.sources / batch
        )
        prior = read(before / "games.json")
        current = read(dest / "games.json")
        changes = []
        for a, b in zip(prior, current, strict=True):
            require(
                a["wall"] == b["wall"] and a["stats"]["v182"] == b["stats"]["v182"],
                "对照组变化",
            )
            for old, new in zip(a["turns"], b["turns"], strict=True):
                require(
                    old["frame"] == new["frame"] and old["actual"] == new["actual"],
                    "弃牌不符",
                )
                if any(
                    old.get(k) != new.get(k)
                    for k in (
                        "valid",
                        "wrong",
                        "blocked",
                        "v183_unsafe",
                        "v183_unpaused",
                        "v183_record_ok",
                    )
                ):
                    changes.append(
                        {
                            "seed": b["seed"],
                            "frame": new["frame"],
                            "old": old,
                            "new": new,
                        }
                    )
        saved(
            out / (batch + ".json"),
            {
                "games": len(current),
                "results": read(dest / "results.json"),
                "changes": changes,
            },
        )
        return [g["wall"] for g in current]


def run(out):
    guard(SAFETY)
    out.mkdir(parents=True, exist_ok=False)
    walls = []
    for batch in ("archive", "holdout", *CACHES):
        walls.extend(rerun(batch, out))
    require(len(walls) == len(set(walls)) == 130, "重复或缺少牌墙")
    guard(SAFETY)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    run(cli.parse_args().out)
