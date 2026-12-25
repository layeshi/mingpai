"""Check label-generation and exported probabilities after final linkage."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from fit_arrival import digest, forward, prob, read, save


def verify(build):
    root = Path("build/b15")
    inp = root / "continuation-bin/first-replay.raw"
    out = root / "continuation-bin/arrival-prob.raw"
    subprocess.run(
        [build / "arrival_arrivals", "153390000", "128", inp], check=True, timeout=120
    )
    assert digest(inp) == digest(root / "continuation-bin/first.raw")
    a = read(inp, 153390000, 128).reshape(-1, 232)
    subprocess.run([build / "arrival_check", inp, out], check=True, timeout=120)
    path = root / "arrival/csArrival.json"
    params = [np.asarray(p, "f") for p in json.loads(path.read_text())["weights"]]
    pred = prob(forward(a[:, :224], params)[2])
    cpp = np.fromfile(out, "f").reshape(-1, 8)
    assert pred.shape == cpp.shape
    error = float(abs(pred - cpp).max())
    assert error < 0.0001
    save(
        Path("brain/evidence/b15/parity/arrival.json"),
        {"rows": len(pred), "error": error, "probe": digest(inp)},
    )
    print(len(pred), error)


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
