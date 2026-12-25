"""Verify all probabilities and successful follow-up discards."""

import json
import subprocess
import sys
from pathlib import Path

from fit import ROOT, forward, np, prob, save
from samples import read

if __name__ == "__main__":
    b = ROOT / "compound-bin"
    p = b / "probe1.raw"
    x = read(p, 155050000, 128)
    out = b / "scores.raw"
    log = subprocess.check_output([Path(sys.argv[1]), p, out], text=True, timeout=180)
    data = np.fromfile(out, "f").reshape(-1, 8)
    w = json.loads(Path("brain/evidence/b15/compound/csCompound.json").read_text())[
        "weights"
    ]
    y = prob(forward(x[:, :256], [np.asarray(t, "f") for t in w])[2])
    error = float(np.abs(data - y).max())
    assert error < 0.0001
    report = {
        "actions": len(x),
        "max_error": error,
        "decisions": [list(map(int, t.split())) for t in log.splitlines()],
    }
    save(Path("brain/evidence/b15/parity/compound.json"), report)
    print(report)
