"""Check score signs and values on all pilot rows with the compiled float coefficients."""

import json
import subprocess
import sys
from pathlib import Path

from samples import ROOT, np, read, save

if __name__ == "__main__":
    folder = ROOT / "continue-bin"
    p = folder / "probe1.raw"
    a = read(p, 154340000, 128)
    path = folder / "estimate.raw"
    subprocess.run([Path(sys.argv[1]), p, path], timeout=60, check=True)
    cpp = np.fromfile(path, "d")
    w = np.array(
        json.loads((ROOT / "continue-win/model.json").read_text())["parameters"]
    )
    y = np.einsum(
        "ijk,ik->ij", w[a[:, 224].astype(int)], np.c_[a[:, :288], np.ones(len(a))]
    )
    score = y[:, 0] * 1.05 + 0.3 * y[:, 8]
    error = float(np.max(abs(cpp - score)))
    assert error < 0.0001 and np.array_equal(cpp > 0, score > 0)
    out = {"n": len(a), "max_error": error}
    save(Path("brain/evidence/b15/parity/continue-win.json"), out)
    print(out)
