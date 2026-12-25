"""Check that each decision is a complete set, including the one chosen teacher action."""

import subprocess
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_balance import check, digest, generate, save


def read(path, first, n):
    table = np.fromfile(path, "f").reshape(-1, 240)
    if not np.isfinite(table).all():
        raise ValueError(path)
    meta = table[:, 224:232].astype(int)
    game, seat, teacher, count, index, kind, chosen, left = meta.T
    begin = np.where(index == 0)[0]
    length = count[begin]
    if not (
        np.array_equal(meta, table[:, 224:232])
        # A rival can win before the selected seat faces a choice.
        and np.all((game + 148000000 >= first) & (game + 148000000 < first + n))
        and np.array_equal(seat, game % 4)
        and np.all(np.diff(game) >= 0)
        and np.isin(teacher, [2, 3, 4, 5]).all()
        and np.isin(chosen, [0, 1]).all()
        and (length >= 2).all()
        and np.array_equal(np.diff(np.r_[begin, len(index)]), length)
        and np.array_equal(index, np.arange(len(index)) - np.repeat(begin, length))
        and np.all(np.add.reduceat(chosen, begin) == 1)
        and np.all((kind >= 0) & (kind < 8))
        and np.array_equal(np.argmax(table[:, 192:200], axis=1), kind)
        and np.max(np.abs(np.add.reduceat(table[:, 96:192], begin, axis=0))) < 0.0001
        and np.all((left >= 0) & (left <= 54))
    ):
        raise ValueError(f"invalid actor decision: {path}")
    if not np.array_equal(meta[:, :4], np.repeat(meta[begin, :4], length, axis=0)):
        raise ValueError("inconsistent action group")
    return table, begin


def collect(root, binary):
    start = monotonic()
    probe = root / "actor-recheck.raw"
    subprocess.run(
        [binary, "147950000", "128", probe], check=True, timeout=check(root, start)
    )
    if digest(probe) != digest(root / "actor-probe.raw"):
        raise ValueError("probe drift")
    a, g = read(probe, 147950000, 128)
    print("checked", len(a), len(g), flush=True)
    out = root / "actor-il"
    files = generate(binary, [], 148000000, 24000, 250, out, start, workers=8)
    report = []
    for i, path in enumerate(files):
        check(root, start)
        a, g = read(path, 148000000 + i * 250, 250)
        report.append(
            {
                "rows": len(a),
                "decisions": len(g),
                "held": i >= 88,
                "no_choice": 250 - len(np.unique(a[:, 224])),
                "legal": a[:, 192:200].sum(0, dtype="d").tolist(),
                "taken": a[a[:, 230] == 1, 192:200].sum(0, dtype="d").tolist(),
            }
        )
    save(out / "groups.json", {"probe": digest(probe), "parts": report})
    print(
        "verified",
        sum(p["rows"] for p in report),
        sum(p["decisions"] for p in report),
        flush=True,
    )


if __name__ == "__main__":
    collect(Path("build/b15"), Path(sys.argv[1]))
