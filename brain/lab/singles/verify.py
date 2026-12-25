"""Compare C++ outputs for all legal singleton options against training-time predictions."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from fit_set import digest, forward, prob, read, save, sigmoid


def verify(build):
    work = Path("build/b15/singles-bin")
    sample = work / "linked.raw"
    output = work / "linked-prob.raw"
    subprocess.run(
        [build / "singles_sample", "154020000", "128", sample], check=True, timeout=120
    )
    assert digest(sample) == digest(work / "extra.raw")
    a = read(sample, 154020000, 128)
    subprocess.run([build / "singles_verify", sample, output], check=True, timeout=90)
    params = [
        np.asarray(p, "f")
        for p in json.loads(
            Path("brain/evidence/b15/singles-train/csSingles.json").read_text()
        )["weights"]
    ]
    z = forward(a[:, :256], params)[-1]
    y = np.column_stack([prob(z[:, :8]), sigmoid(z[:, 8:])])
    cpp = np.fromfile(output, "f").reshape(-1, 10)
    assert cpp.shape == y.shape
    err = float(abs(y - cpp).max())
    assert err < 1.0e-4
    save(
        Path("brain/evidence/b15/parity/singles.json"),
        {"rows": len(y), "probe": digest(sample), "max_error": err},
    )
    print("checked", len(y), err)


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
