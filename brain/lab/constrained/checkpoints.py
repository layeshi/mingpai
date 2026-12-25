"""Verify policy lineage and reconstruct the predeclared snapshots."""

import gzip
import json
import sys
from pathlib import Path

from train import BIN, INITIAL, OUT, ROOT, SOURCE, digest, feedback, np


def read(path):
    return json.loads(path.read_text())


def main(distinct=False):
    out = OUT.parent / "distinct" if distinct else OUT
    binary = ROOT / "distinct-bin/play" if distinct else BIN / "play"
    rounds = 4 if distinct else 6
    first = 156700000 if distinct else 156050000

    complete = read(out / "complete.json")
    plan = read(out / "plan.json")
    assert complete["rounds"] == rounds and complete["seconds"] < 3600
    assert plan["binary"] == digest(binary) and plan["source"] == digest(SOURCE)
    previous = digest(SOURCE)
    selected = []
    price = INITIAL.copy()
    state = np.zeros(3)
    for j in range(1, rounds + 1):
        dest = out / str(j)
        info = read(dest / "audit.json")
        name = f"csDistinct{j}" if distinct else f"csAdaptive{j}"
        raw = ROOT / (f"distinct-r{j}" if distinct else f"constrained-r{j}")
        path = raw / (name + ".json")
        schedule = read(dest / "plan.json")
        assert (
            schedule["first"] == first + (j - 1) * 100000 and schedule["count"] == 16000
        )
        assert (
            info["source"]
            == previous
            == read(path)["source"]
            == read(dest / "rollout.json")["policy_hash"]
        )
        assert info["model"] == digest(path)
        assert info["frozen"] == digest(dest / (name + ".json.gz"))
        assert path.read_bytes() == gzip.decompress(
            (dest / (name + ".json.gz")).read_bytes()
        )
        assert info["held_walls"] == 2000
        if distinct:
            ref = read(OUT / str(j) / "audit.json")
            assert ref["utility"] == info["utility"]
            r = read(dest / "rollout.json")
            assert r["paired"] and r["distinct"]
            assert sum(v["alternatives"] for v in r["parts"]) == info["different"]
        else:
            assert np.allclose(
                info["utility"],
                [0.3, 1.05, price[0], price[1], -price[2], -0.45, 0.0, 1.0],
            )
            price, state = feedback(np.asarray(info["main"])[[2, 3, 4]], price, state)
            assert np.allclose(price, info["next_price"])
        assert all(
            abs(q["held"]["divergence"]) <= 0.05
            for q in read(dest / "update.json")["history"]
        )
        assert len(info["compressed"]) == 64
        assert all(digest(raw / f) == h for f, h in info["compressed"].items())
        if j in (2, 4, 6):
            selected.append((name, path))
        previous = digest(path)
    assert complete["final"] == previous
    for name, path in selected:
        inc = path.with_suffix(".inc")
        for src, dst in ((path, out / path.name), (inc, Path("brain/src") / inc.name)):
            if dst.exists():
                assert digest(src) == digest(dst)
            else:
                dst.write_bytes(src.read_bytes())
        print(name, digest(path))


if __name__ == "__main__":
    assert sys.argv[1:] in ([], ["--distinct"])
    main(bool(sys.argv[1:]))
