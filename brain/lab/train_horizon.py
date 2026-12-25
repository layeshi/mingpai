"""Separate Changsha payouts after a surviving discard, with draw noise controls."""

import json
import subprocess
import sys
from pathlib import Path
from time import monotonic

from fit_threat import check, digest, np, optimize, save
from train_balance import generate


def read(path):
    a = np.fromfile(path, "f").reshape(-1, 269)
    if not np.isfinite(a).all():
        raise ValueError(path)
    y = a[:, 256:264]
    if not np.isin(y[:, :6], [0, 1]).all() or (y[:, :6].sum(1) > 1).any():
        raise ValueError("invalid payout")
    scores = y[:, 0] + 6 * y[:, 1] + 3 * y[:, 2] + 18 * y[:, 3] - 6 * y[:, 6]
    if not np.allclose(scores, y[:, 7] * 6, atol=1e-5):
        raise ValueError("payout mismatch")
    return a


def collect(root, binary, start):
    folder = root / "horizon"
    probe = root / "horizon-probe.raw"
    if probe.exists():
        raise FileExistsError(probe)
    subprocess.run(
        [binary, "135950000", "128", probe], timeout=check(root, start), check=True
    )
    a = read(probe)
    if len(a) < 300:
        raise ValueError("insufficient rows")
    print("checked", a.shape, flush=True)
    generate(binary, [], 136000000, 144000, 1000, folder, start)
    save(
        folder / "probe.json",
        {"first": 135950000, "walls": 128, "rows": len(a), "sha256": digest(probe)},
    )


def fit(folder, start):
    files = json.loads((folder / "samples.json").read_text())["hashes"]
    assert len(files) == 144

    def load(names, train):
        count = sum((folder / n).stat().st_size for n in names) // (4 * 269)
        out = np.empty((count, 264), "f")
        i = 0
        for name in names:
            check(folder, start)
            p = folder / name
            if digest(p) != files[name]:
                raise ValueError(name)
            a = read(p)
            out[i : i + len(a)] = a[:, :264]
            if train:
                z = out[i : i + len(a)]
                z[:, 258:260] += a[:, 264:266]
                z[:, 261:264] += a[:, 266:269]
                if z[:, [258, 259, 261, 262]].min() < -0.00005:
                    raise ValueError("negative conditional count")
            i += len(a)
        assert i == count
        return out

    names = sorted(files)
    train = load(names[:-8], True)
    valid = load(names[-8:], False)
    save(
        folder / "labels.json",
        {
            "training": train[:, 256:].mean(axis=0, dtype="d").tolist(),
            "check": valid[:, 256:].mean(axis=0, dtype="d").tolist(),
            "rows": [len(train), len(valid)],
        },
    )
    optimize(train, valid, "csHorizon", folder, start)
    save(folder / "done.json", {"seconds": monotonic() - start})


if __name__ == "__main__":
    root = Path("build/b15")
    start = monotonic()
    if len(sys.argv) > 1:
        collect(root, Path(sys.argv[1]), start)
    fit(root / "horizon", start)
