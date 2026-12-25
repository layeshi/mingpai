"""Compare all eight probabilities from the desktop evaluator with the trainer."""

import subprocess
import sys
from pathlib import Path

from fit_futures import EVIDENCE, ROOT, forward, np, prob, save, weights
from futures.collect import read

if __name__ == "__main__":
    probe = ROOT / "futures-bin/probe1.raw"
    a = read(probe, 154100000, 128)
    short = ROOT / "futures-bin/probe240.raw"
    a[:, :240].copy().tofile(short)
    results = {}
    for k, name in [(804, "csFutureOne"), (805, "csFutureFour")]:
        out = ROOT / "futures-bin" / f"predictions-{k}.raw"
        subprocess.run([Path(sys.argv[1]), short, out, str(k)], check=True, timeout=120)
        p = np.fromfile(out, "f").reshape(-1, 8)
        q = prob(
            forward(a[:, :224], weights(EVIDENCE / "futures-train" / (name + ".json")))[
                -1
            ]
        )
        assert p.shape == q.shape and np.isfinite(p).all()
        err = float(np.abs(p - q).max())
        assert err < 0.0001
        results[name] = {"n": len(p), "max_error": err}
    save(EVIDENCE / "parity/futures.json", results)
    print(results)
