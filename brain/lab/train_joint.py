"""Generate legal alternate discards and use the judge's actual response as the label."""

from pathlib import Path
import sys
import subprocess
import time
from fit_threat import fit
from train_balance import generate, np, save, digest


def run(root, binary, rule):
    folder = root / ("joint-" + rule)
    probe = root / ("joint-" + rule + "-probe.raw")
    if probe.exists():
        raise FileExistsError(probe)
    start = 121850000 if rule == "sc" else 121900000
    subprocess.run([binary, rule, str(start), "48", probe], check=True, timeout=120)
    a = np.fromfile(probe, "f").reshape(-1, 200)
    y = a[:, 192:]
    assert (
        len(a) > 0
        and np.isfinite(a).all()
        and (y[:, 2] <= y[:, 1]).all()
        and (y[:, 1] <= y[:, 0]).all()
    )
    assert np.all((y[:, 6] > 0) == (y[:, 0] == 1)) and np.allclose(
        y[:, 7] * 3, np.rint(y[:, 7] * 3)
    )
    if rule == "cs":
        assert not np.any(y[:, 5]) and np.allclose(y[:, 6] * 6, y[:, 0] + 5 * y[:, 1])
    print(rule, "probe", len(a), y.mean(0), flush=True)
    generate(
        binary,
        [rule],
        122000000 if rule == "sc" else 123000000,
        144000,
        2000,
        folder,
        time.monotonic(),
    )
    fit(folder, rule + "Joint", folder / "model")
    save(
        folder / "model/probe.json",
        dict(
            hash=digest(probe),
            first=start,
            walls=48,
            examples=len(a),
            averages=y.mean(0, dtype="d").tolist(),
        ),
    )


if __name__ == "__main__":
    run(Path("build/b15"), Path(sys.argv[1]), sys.argv[2])
