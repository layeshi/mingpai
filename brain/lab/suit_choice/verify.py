"""Compare all predicted outcomes, including each branch and all three utilities."""

import json
import subprocess
import sys
from pathlib import Path

from fit import MARGIN, ROOT, SPEC, np, save
from samples import read

if __name__ == "__main__":
    folder = ROOT / "suit-choice-bin"
    p = folder / "probe1.raw"
    a = read(p, 154480000, 128)
    path = folder / "estimate.raw"
    subprocess.run([Path(sys.argv[1]), p, path], timeout=60, check=True)
    cpp = np.fromfile(path, "d").reshape(-1, 2, 12)
    m = json.loads((ROOT / "suit-choice/model.json").read_text())["models"]
    w = np.array([r["weights"] for r in m])
    y = np.einsum("ijk,lk->lij", w, np.c_[a[:, :288], np.ones(len(a))])
    error = float(np.max(abs(cpp - y)))
    assert error < 0.0001 and np.array_equal(cpp @ SPEC.T > MARGIN, y @ SPEC.T > MARGIN)
    out = {"n": len(a), "max_error": error}
    save(Path("brain/evidence/b15/parity/suit-choice.json"), out)
    print(out)
