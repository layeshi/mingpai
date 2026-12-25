"""Supervision for keeping an original singleton, using only the other branches."""

import subprocess
import sys
from pathlib import Path
from time import monotonic

import numpy as np
from collect_set import check, collect, digest, read, save, split, summary


def retained(a):
    begin, n, _ = split(a)
    k = a[:, 258].astype(int)
    size = a[:, 259].astype(int)
    mask = a[:, 270:272].astype(int)
    assert (mask >= 0).all() and (mask < (1 << size)[:, None]).all()
    assert np.all((mask[:, 0] & mask[:, 1]) == 0)
    assert np.all((mask & (1 << k)[:, None]) == 0)
    assert np.all((mask[:, 1] == 0) | (a[:, 275] == 1))
    bits = (mask[:, :, None] >> np.arange(int(n.max()))) & 1
    assert np.array_equal(bits[:, 0].sum(1), a[:, 298] + a[:, 303])
    assert np.all(bits[:, 1].sum(1) <= 1)
    total = np.add.reduceat(bits, begin, axis=0)
    per = total[np.repeat(np.arange(len(n)), n), :, k]
    return per / (size - 1)[:, None]


def run(binary):
    root = Path("build/b15")
    start = monotonic()
    out = root / "singles-train"
    for tag in ("extra", "extra-repeat"):
        subprocess.run(
            [binary, "154020000", "128", root / f"singles-bin/{tag}.raw"],
            check=True,
            timeout=check(root, start),
        )
    probe = root / "singles-bin/extra.raw"
    assert digest(probe) == digest(root / "singles-bin/extra-repeat.raw")
    x = read(probe, 154020000, 128)
    print("check", len(x), retained(x).mean(0), flush=True)
    paths = collect(binary, 154030000, 40960, 64, out, start, workers=2)
    parts = []
    for path in paths:
        check(out, start)
        a = read(path, int(path.stem), 64)
        retained(a)
        parts.append(a)
    info = {"probe": digest(probe), "seconds": monotonic() - start}
    for k, items in [("train", parts[:576]), ("held", parts[576:])]:
        a = np.concatenate(items)
        z = summary(a)
        z["retained"] = retained(a).mean(0).tolist()
        info[k] = z
        print(k, z["groups"], z["rows"], z["retained"], flush=True)
    save(out / "overview.json", info)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
