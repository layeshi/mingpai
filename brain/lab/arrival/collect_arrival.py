"""Audit each 27-tile group before fitting the first-availability model."""

import subprocess
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "continuation"))
from diagnose import check, collect, digest, save


def read(path, first, count):
    a = np.fromfile(path, "f").reshape(-1, 27, 232)
    assert np.isfinite(a).all()
    meta = a[:, :, 224:].astype(int)
    assert np.array_equal(meta, a[:, :, 224:])
    wall = meta[:, 0, 0] + 153400000
    assert (
        np.all(np.diff(wall) > 0) and wall.min() >= first and wall.max() < first + count
    )
    for k in [0, 1, 3, 6, 7]:
        assert np.all(meta[:, :, k] == meta[:, 0:1, k])
    assert np.all(meta[:, 0, 1] == wall % 4)
    assert np.all(meta[:, :, 2] == np.arange(27)[None, :])
    assert np.all(a[:, :, 217] == (meta[:, :, 2] == meta[:, :, 3]))
    assert np.isin(meta[:, :, 4], np.arange(9)).all()
    assert np.array_equal(meta[:, :, 5] > 0, np.isin(meta[:, :, 4], np.arange(1, 7)))
    win = meta[:, 0, 6] > 0
    assert np.array_equal(win, meta[:, 0, 7] >= 0)
    assert np.array_equal(meta[win, 0, 6], meta[win, meta[win, 0, 7], 4])
    return a


def run(binary):
    start = monotonic()
    root = Path("build/b15")
    probe = root / "continuation-bin/first-repeat.raw"
    subprocess.run(
        [binary, "153390000", "128", probe], timeout=check(root, start), check=True
    )
    assert digest(probe) == digest(root / "continuation-bin/first.raw")
    print("probe", read(probe, 153390000, 128).shape, flush=True)
    out = root / "arrival"
    paths = collect(binary, 153400000, 96000, 250, out, start)
    parts = []
    for i, p in enumerate(paths):
        check(out, start)
        a = read(p, 153400000 + i * 250, 250)
        parts.append(
            {
                "groups": len(a),
                "held": i >= 360,
                "kinds": np.bincount(
                    a[:, :, 228].astype(int).ravel(), minlength=9
                ).tolist(),
                "wait_hits": int((a[:, 0, 230] > 0).sum()),
            }
        )
    save(out / "groups.json", {"probe": digest(probe), "parts": parts})
    print("groups", sum(p["groups"] for p in parts), "seconds", monotonic() - start)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
