"""Measure how often each preset would actually change an original 762 trajectory."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_balance import check, digest, save


def run(binary):
    start = monotonic()
    root = Path("build/b15")
    items = json.loads((root / "arrival-test/parity.json").read_text())["items"]
    assert len(items) == 8 and all(len(w) == 24 and w[23] == 798 for w in items)
    data = " ".join(str(a) for w in items for a in w).encode()
    out = root / "arrival-scope"
    out.mkdir()
    save(
        out / "plan.json",
        {
            "first": 153510000,
            "n": 4096,
            "workers": 2,
            "binary": digest(binary),
            "items": items,
        },
    )

    def job(first):
        text = subprocess.check_output(
            [binary, str(first), "128"], input=data, timeout=check(out, start)
        )
        path = out / f"{first}.txt"
        path.write_bytes(text)
        a = np.loadtxt(path, dtype=int)
        assert a.shape == (128, 13) and np.array_equal(a[:, 0], first + np.arange(128))
        return a[:, 1:], digest(path)

    with ThreadPoolExecutor(2) as pool:
        arrays, hashes = zip(
            *pool.map(job, range(153510000, 153514096, 128)), strict=True
        )
    a = np.concatenate(arrays)
    result = {
        "events": a.sum(0).tolist(),
        "games": (a > 0).sum(0).tolist(),
        "hashes": list(hashes),
        "seconds": monotonic() - start,
    }
    save(out / "report.json", result)
    print(result["events"], result["games"], flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
