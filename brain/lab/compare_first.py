"""Match first action disagreements to already archived full-game results."""

import gzip
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from screen_mates import arm
from train_balance import check
from train_regional import ROOT, digest, parse, save


def run(binary):
    root = ROOT / "evidence/b15"
    work = Path("build/b15/difference")
    work.mkdir(exist_ok=True)

    def read(p):
        return json.loads(p.read_text())

    start = time.monotonic()
    base = arm(3, 100, 600)
    labels = {}
    sources = []
    offset = 0
    blocks = []
    for name, index in [
        ("mates", 4),
        ("commit", 0),
        ("eyes", 0),
        ("eyes-fit", 0),
        ("post", 0),
    ]:
        folder = root / (name + "-test")
        m = read(folder / "comparison.json")
        w = m["items"][index]
        if w != base:
            parity = read(root / (name.removesuffix("-fit") + "-parity") / "same.json")
            assert parity["items"] == [base, w] and parity[
                "identical_non_timing_columns"
            ] == [0, 1]
        first, count = m["first"], m["count"]
        assert m["rule"] == "cs" and first >= offset and count % 256 == 0
        offset = first + count
        sources.append([name, index, first, count])

        def rows(p, first=first, count=count):
            return np.array(parse(gzip.decompress(p.read_bytes()), first, count))

        c = folder / f"cs-candidate-{index}.tsv.gz"
        assert m["tables"][c.name] == digest(c)
        old = rows(folder / "reference/cs-base-B14.tsv.gz")
        new = rows(c)
        assert np.array_equal(new[:, 2:9].mean(0), m["rows"][index])
        for a, b in zip(old, new, strict=True):
            assert np.array_equal(a[:2], b[:2])
            labels[tuple(a[:2])] = (a, b)
        blocks.extend(range(first, first + count, 256))
    assert len(labels) == 98304

    def replay(first):
        output = subprocess.check_output(
            [binary, str(first), "256"], timeout=check(work, start)
        )
        if len(output.splitlines()) != 1024:
            raise ValueError(first)
        return output

    output = root / "first-difference.tsv.gz"
    with ThreadPoolExecutor(4) as pool:
        matches = b"".join(pool.map(replay, blocks))
    output.write_bytes(gzip.compress(matches, mtime=0))
    groups = {}
    for raw in matches.decode().splitlines():
        seed, s, phase, first, second, left, sets, suit, pair, eye, end, big = (
            raw.split()
        )
        a, b = labels.pop((int(seed), int(s)))
        if phase == "SAME":
            assert np.array_equal(a[:-2], b[:-2])

        def outcomes(r):
            pure = r[2] - r[9] - r[10]
            return np.asarray([*r[2:7], pure == 6, pure == 18, pure])

        keys = ["all", first + "_" + second, phase]
        if phase == "SAME":
            keys = ["all", "same"]
        if first == second == "PLAY":
            keys += [
                f"{name}_{d}"
                for name, d in zip(
                    ["suit", "pair", "eye", "terminal"],
                    [suit, pair, eye, end],
                    strict=True,
                )
            ]
            keys.append("left_" + str(int(left) // 12))
            keys.append("sets_" + sets)
        if first == "HU":
            keys.append("offered_big_" + big)
        x, y = outcomes(a), outcomes(b)
        for key in set(keys):
            groups.setdefault(key, []).append([x, y])
    assert not labels
    report = {
        "sources": sources,
        "binary": digest(binary),
        "archive": digest(output),
        "columns": [
            "net",
            "win",
            "deal",
            "cost",
            "high",
            "big_ron",
            "big_self",
            "unscaled_net",
        ],
        "groups": {},
    }
    for key, sub in sorted(groups.items()):
        a, b = np.asarray(sub).transpose(1, 0, 2)
        delta = (b - a).sum(0)
        print(key, len(sub), delta.tolist())
        report["groups"][key] = {
            "games": len(sub),
            "B14": a.sum(0).tolist(),
            "B15": b.sum(0).tolist(),
            "difference": delta.tolist(),
        }
    save(root / "first-difference.json", report)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
