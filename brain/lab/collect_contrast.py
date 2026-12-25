"""Record two choices at the same turn under the frozen route selector."""

import subprocess
import sys
from pathlib import Path
from time import monotonic

from train_balance import check, digest, generate, np, save


def collect(root, binary):
    start = monotonic()
    folder = root / "contrast"
    p = root / "contrast-recheck.raw"
    subprocess.run(
        [binary, "146950000", "128", p], check=True, timeout=check(root, start)
    )
    assert digest(p) == digest(root / "contrast-probe.raw")
    a = np.fromfile(p, "f").reshape(-1, 280)
    assert len(a) >= 64 and np.isfinite(a).all()
    assert np.isin(a[:, [232, 234, 235]], [0, 1]).all()
    print("probe", a.shape, flush=True)
    generate(binary, [], 147000000, 160000, 1000, folder, start, workers=8)
    save(
        folder / "probe.json",
        {"first": 146950000, "walls": 128, "rows": len(a), "digest": digest(p)},
    )


if __name__ == "__main__":
    collect(Path("build/b15"), Path(sys.argv[1]))
