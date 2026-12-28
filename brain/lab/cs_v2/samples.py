"""Collect paired cs-v2 continuations, split only at complete wall boundaries."""

import argparse
import subprocess
from pathlib import Path
from time import monotonic

from evaluate import check, digest, np, save
from train_balance import generate

FIRST, WALLS, HELD, BATCH = 161000000, 98304, 8192, 256


def read(path, first, n):
    a = np.fromfile(path, "f").reshape(-1, 544)
    m = a[:, 512:528]
    seed, seat, step, i, j, size, k, l, left, opp = m[:, :10].astype(int).T
    seed += FIRST
    same = np.diff(seed) == 0
    if not (
        len(a)
        and np.isfinite(a).all()
        and np.array_equal(m, m.astype(int))
        and (m[:, 12] == 2).all()
        and first <= seed.min() <= seed.max() < first + n
        and np.array_equal(seat, seed % 4)
        and np.all(np.diff(seed) >= 0)
        and np.all((i != j) & (i >= 0) & (j >= 0) & (i < size) & (j < size))
        and np.all(np.diff(step)[same] > 0)
        and np.isin(opp, [0, 2]).all()
        and np.array_equal(a[:, 192:200], np.eye(8)[k])
        and np.array_equal(a[:, 448:456], np.eye(8)[l])
        and np.allclose(left, 54 * a[:, 200])
        and np.array_equal(a[:, 200], a[:, 456])
        and np.array_equal(a[:, 239], seat == 0)
        and np.all(np.diff(a[:, 528:536], axis=0)[same] == 0)
    ):
        raise ValueError(f"invalid decision or wall in {path}")
    y = a[:, 528:].reshape(-1, 8)
    net, win, big, loss, cost, draw, high_draw, paid = y.T
    if not (
        np.isin(y[:, [1, 2, 3, 5, 6, 7]], [0, 1]).all()
        and np.all((win + loss + paid <= 1) & (big <= win) & (draw <= win))
        and np.array_equal(high_draw, big * draw)
        and np.array_equal(net > 0, win > 0)
        and np.array_equal(cost > 0, loss > 0)
        and np.all(net[loss == 1] == -cost[loss == 1])
        and np.array_equal(net < 0, loss + paid > 0)
        and np.all(net[big == 1] >= 6)
    ):
        raise ValueError(f"invalid outcome in {path}")
    return a


def collect(build):
    start = monotonic()
    binary = build / "cs_v2_collect"
    probe = []
    for index in range(2):
        p = build / f"probe-{index}.raw"
        subprocess.run(
            [binary, "160990000", "128", p], check=True, timeout=check(build, start)
        )
        read(p, 160990000, 128)
        probe.append(digest(p))
    if probe[0] != probe[1]:
        raise ValueError("nonrepeatable pilot")
    print("pilot ok", probe[0], flush=True)
    folder = build / "pairs"
    files = generate(binary, [], FIRST, WALLS, BATCH, folder, start)
    report = []
    for i, path in enumerate(files):
        first = FIRST + i * BATCH
        a = read(path, first, BATCH)
        report.append(
            {
                "first": first,
                "held": first >= FIRST + WALLS - HELD,
                "pairs": len(a),
                "sampled_walls": len(np.unique(a[:, 512])),
            }
        )
    save(
        folder / "checked.json",
        {
            "rule": "cs-v2",
            "pilot": probe[0],
            "groups": report,
            "seconds": monotonic() - start,
        },
    )
    print("checked", sum(r["pairs"] for r in report), "pairs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    collect(parser.parse_args().build)
