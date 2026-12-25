"""Require identical Python and C++ decisions on all defensive held-out positions."""

import json
import subprocess
import sys
from pathlib import Path

from fit import MARGIN, PREF, ROOT, np, parts, predict, save

if __name__ == "__main__":
    _, h = parts(ROOT / "replicas")
    h = h[h[:, 498] == 1]
    m = json.loads((ROOT / "replicas/model.json").read_text())["models"][4]
    scores = predict(h, m) @ PREF.T
    folder = ROOT / "replicas-bin"
    src = folder / "held.raw"
    h[:, :496].tofile(src)
    out = folder / "scores.raw"
    subprocess.run([Path(sys.argv[1]), src, out], check=True, timeout=60)
    actual = np.fromfile(out, "d").reshape(-1, 2)
    error = float(np.abs(actual - scores).max())
    changes = (actual > MARGIN).sum(0).tolist()
    assert error < 1.0e-4 and np.array_equal(actual > MARGIN, scores > MARGIN)
    assert changes == [35, 62]
    doc = {"rows": len(actual), "changes": changes, "max_error": error}
    save(Path("brain/evidence/b15/parity/replicas.json"), doc)
    print(doc)
