"""Generate player-view tensors and validate every assignment before learning."""

import subprocess
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_balance import check, digest, generate, save


def read(path, first, n):
    table = np.fromfile(path, "f").reshape(-1, 3, 27, 280)
    counts = np.loadtxt(str(path) + ".counts", dtype=int)
    assert len(table) == counts[0] and sum(counts) == n and np.isfinite(table).all()
    y = table[:, :, :, 272:].astype(int)
    assert np.array_equal(y, table[:, :, :, 272:])
    wall = y[:, 0, 0, 0] + 151000000
    assert np.all(np.diff(wall) > 0) and wall.min() >= first and wall.max() < first + n
    assert np.all(y[:, :, :, 0] == y[:, 0:1, 0:1, 0]) and np.all(
        y[:, :, :, 1] == wall[:, None, None] % 4
    )
    assert np.all(y[:, :, :, 2] == np.arange(3)[None, :, None]) and np.all(
        y[:, :, :, 3] == np.arange(27)
    )
    assert np.all(y[:, :, :, 4] == y[:, :, 0:1, 4]) and np.all(
        y[:, :, :, 5] == y[:, 0:1, 0:1, 5]
    )
    assert np.all(y[:, :, :, 6].sum(2) == y[:, :, 0, 4])
    assert np.all(y[:, :, :, 7] == y[:, 0:1, :, 7]) and np.all(
        y[:, 0, :, 7].sum(1) == y[:, 0, 0, 5]
    )
    assert np.all(y[:, :, :, 6:] >= 0)
    unseen = table[:, :, :, 261] * 4
    assert np.all(unseen == y[:, :, :, 6].sum(1, keepdims=True) + y[:, :, :, 7])
    assert np.all(unseen + 4 * table[:, :, :, 262] + 4 * table[:, :, :, 263] == 4)
    return table, counts


def collect(root, binary):
    start = monotonic()
    probe = root / "belief-check.raw"
    subprocess.run(
        [binary, "150950000", "128", probe], timeout=check(root, start), check=True
    )
    assert digest(probe) == digest(root / "belief-probe.raw")
    _a, parts = read(probe, 150950000, 128)
    print("verified", parts, flush=True)
    folder = root / "belief"
    files = generate(binary, [], 151000000, 64000, 500, folder, start, workers=8)
    report = []
    for i, path in enumerate(files):
        check(folder, start)
        _data, c = read(path, 151000000 + 500 * i, 500)
        report.append(
            {
                "held": i >= 120,
                "counts": c.tolist(),
                "size_hash": digest(Path(str(path) + ".counts")),
            }
        )
    save(
        folder / "groups.json",
        {
            "probe": digest(probe),
            "columns": ["included", "no_turn", "melds", "observed_counts"],
            "groups": report,
        },
    )
    print("totals", np.sum([row["counts"] for row in report], axis=0))


if __name__ == "__main__":
    collect(Path("build/b15"), Path(sys.argv[1]))
