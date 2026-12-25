"""Compare exported joint probabilities and rerun the same probe."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from fit import activate, digest, forward, prior, read, save


def verify(build):
    folder = Path("build/b15/table-bin")
    sample = folder / "probe-replay.raw"
    out = folder / "probabilities.raw"
    subprocess.run(
        [build / "table_sample", "153590000", "128", sample], check=True, timeout=120
    )
    assert digest(sample) == digest(folder / "sample.raw")
    x, y, _ = read(sample, 153590000, 128)
    subprocess.run([build / "table_check", sample, out], check=True, timeout=120)
    params = [
        np.asarray(q, "f")
        for q in json.loads(
            Path("brain/evidence/b15/joint-table/csTable.json").read_text()
        )["parameters"]
    ]
    expected = activate(forward(x, params)[-1] + prior(x))
    actual = np.fromfile(out, "f").reshape(y.shape)
    error = float(np.max(abs(expected - actual)))
    assert error < 0.00001
    assert (actual[..., 0].sum(1) <= 1.000001).all() and (
        actual[..., 5].sum(2) <= 1.000001
    ).all()
    save(
        Path("brain/evidence/b15/parity/joint-table.json"),
        {
            "probe": digest(sample),
            "positions": len(x),
            "values": actual.size,
            "max_error": error,
        },
    )
    print(len(x), actual.size, error)


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
