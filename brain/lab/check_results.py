import json
import sys
import subprocess
from pathlib import Path
from train_regional import digest, save
import numpy as np


def verify(binary, samples, folder):
    model = json.loads((folder / "csResults.json").read_text())
    hashes = json.loads((samples / "samples.json").read_text())["hashes"]
    path = samples / sorted(hashes)[-1]
    if digest(path) != hashes[path.name]:
        raise ValueError(path)
    x = np.fromfile(path, "f").reshape(-1, 265)[:256, :256].copy()
    w, b, u, c, r, d = [np.array(z, "f") for z in model["weights"]]
    logits = np.maximum(np.maximum(x @ w + b, 0) @ u + c, 0) @ r + d
    a = np.exp(logits - logits.max(1, keepdims=True))
    expected = a / a.sum(1, keepdims=True)
    raw = subprocess.check_output([binary], input=x.tobytes(), timeout=60)
    got = np.fromstring(raw.decode(), sep=" ").reshape(256, 9)
    err = np.max(abs(expected - got))
    if (
        not np.isfinite(got).all()
        or err > 2.0e-5
        or np.max(abs(got.sum(1) - 1)) > 1.0e-6
    ):
        raise ValueError(err)
    info = dict(
        binary=digest(binary),
        samples=digest(path),
        rows=256,
        classes=9,
        maximum_error=float(err),
    )
    save(folder / "inference.json", info)
    print(info)


if __name__ == "__main__":
    verify(
        Path(sys.argv[1]),
        Path("build/b15/temporal"),
        Path("brain/evidence/b15/results"),
    )
