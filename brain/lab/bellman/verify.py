"""Compare all eight probabilities from the desktop evaluator with the trainer."""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bellman.samples import read
from futures.fit_futures import EVIDENCE, ROOT, forward, np, prob, save, weights

if __name__ == "__main__":
    probe = ROOT / "bellman-bin/probe1.raw"
    a = read(probe, 154650000, 128)
    short = ROOT / "bellman-bin/probe240.raw"
    a[:, :240].copy().tofile(short)
    results = {}
    for k, name in [(809, "csBellmanOne"), (810, "csBellmanFour")]:
        out = ROOT / "bellman-bin" / f"predictions-{k}.raw"
        subprocess.run([Path(sys.argv[1]), short, out, str(k)], check=True, timeout=120)
        p = np.fromfile(out, "f").reshape(-1, 8)
        q = prob(
            forward(a[:, :224], weights(EVIDENCE / "bellman" / (name + ".json")))[-1]
        )
        assert p.shape == q.shape and np.isfinite(p).all()
        err = float(np.abs(p - q).max())
        assert err < 0.0001
        results[name] = {"n": len(p), "max_error": err}
    save(EVIDENCE / "parity/bellman.json", results)
    print(results)
