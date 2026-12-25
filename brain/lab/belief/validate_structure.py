"""Compare independent simulated hands with structure-aware samples before using them for play."""

import io
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
from collect import check, digest, generate, read, save


def run(binary, audit):
    start = monotonic()
    root = Path("build/b15")
    out = root / "shape-check"
    probe = root / "structure-probe2.raw"
    subprocess.run(
        [binary, "151960000", "128", probe], timeout=check(root, start), check=True
    )
    assert digest(probe) == digest(root / "structure-check.raw")
    files = generate(binary, [], 152000000, 8000, 500, out, start, workers=8)

    def test(job):
        i, p = job
        a, counts = read(p, 152000000 + 500 * i, 500)
        raw = subprocess.check_output([audit, p], timeout=check(root, start))
        z = np.loadtxt(io.BytesIO(raw))
        assert z.shape == (len(a) * 9, 26)
        return z, counts

    with ThreadPoolExecutor(8) as pool:
        data, counts = zip(*pool.map(test, enumerate(files)), strict=True)
    table = np.vstack(data)
    report = {
        "audit": digest(audit),
        "counts": np.sum(counts, axis=0).tolist(),
        "columns": ["pairs", "triples", "links", "isolated", "ready", "high", "live", "live_high", "types", "high_types"],
    }
    old = None
    for k in (0, 16, 64):
        a = table[table[:, 0] == k]
        if old is not None:
            assert np.array_equal(a[:, 6:16], old)
        old = a[:, 6:16]
        results = {"us": float(a[:, 5].mean() * 1e6)}
        for label, ix in [
            ("all", a[:, 1] > 0),
            ("late", a[:, 1] <= 38),
            ("closed", a[:, 2] == 0),
            ("open", a[:, 2] >= 2),
        ]:
            y = a[ix]
            means = y[:, 6:].mean(0).reshape(2, 10)
            results[label] = {
                "rows": len(y),
                "mse": float(y[:, 4].mean()),
                "truth": means[0].tolist(),
                "generated": means[1].tolist(),
            }
            if label in ("all", "late"):
                print(
                    k,
                    label,
                    len(y),
                    results[label]["mse"],
                    means.round(4),
                    results["us"],
                    flush=True,
                )
        report[str(k)] = results
    save(out / "summary.json", report)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
