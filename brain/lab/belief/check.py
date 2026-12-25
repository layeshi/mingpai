"""Verify the integer sampler, using held labels only after prediction."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from fit import prior, project, read, save, soft

root = Path("build/b15")
src = root / "belief-probe.raw"
out = root / "belief-projection.raw"
a, counts = read(src, 150950000, 128)
x = a[:, :, :, :272].reshape(-1, 272)
p = prior(x)
params = json.loads((root / "belief/csBelief.json").read_text())["weights"]
w, b, u, c, v, d = [np.asarray(q, "f") for q in params]
logits = np.maximum(np.maximum(x @ w + b, 0) @ u + c, 0) @ v + d
est = soft(logits + np.log(p.clip(1.0e-40))) @ np.arange(5)
reference, _ = project(x, est)
boards, elapsed = subprocess.check_output(
    [sys.argv[1], src, out], text=True, timeout=120
).split()
assert int(boards) == int(counts[0])
expected, sampled = np.fromfile(out, "d").reshape(-1, 2, 4, 27).transpose(1, 0, 2, 3)
err = float(abs(expected - reference).max())
assert err < 1e-5
report = {
    "boards": int(boards),
    "draws": 256 * int(boards),
    "microseconds_per_sample": 1e6 * float(elapsed) / (256 * int(boards)),
    "max_inference_error": err,
    "sample_mean_rmse": float(np.sqrt(np.mean((sampled - expected) ** 2))),
}
for name, y in [
    ("natural", (p @ np.arange(5)).reshape(-1, 3, 27)),
    ("projected", expected[:, :3]),
    ("sampled", sampled[:, :3]),
]:
    report[name] = float(((y - a[:, :, :, 278]) ** 2).mean())
print(report)
save(Path("brain/evidence/b15/belief/projection.json"), report)
