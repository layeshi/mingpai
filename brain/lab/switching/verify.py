"""Verify action margins and signs over all recorded holdout positions."""

import json
import subprocess
import sys
from pathlib import Path

from samples import HELD, ROOT, load, np, save

if __name__ == "__main__":
    folder = ROOT / "switching-bin"
    a = load(ROOT / "switching")
    h = a[a[:, 512] >= HELD - 154740000]
    p = folder / "held.raw"
    h.tofile(p)
    out = folder / "scores.raw"
    subprocess.run([Path(sys.argv[1]), p, out], check=True, timeout=60)
    actual = np.fromfile(out, "d")
    w = np.asarray(
        json.loads((ROOT / "switching/model.json").read_text())["models"][1]["weights"]
    )
    score = np.c_[h[:, :512], np.ones(len(h))] @ (0.3 * w[0] + 1.05 * w[1])
    error = float(np.abs(actual - score).max())
    assert error < 0.0001 and np.array_equal(actual > 0, score > 0)
    result = {"rows": len(h), "changes": int((actual > 0).sum()), "max_error": error}
    save(Path("brain/evidence/b15/parity/switching.json"), result)
    print(result)
