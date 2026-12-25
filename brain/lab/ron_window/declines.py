"""Check every first declined big ron, with only the original seat changed."""

import io
import json
import subprocess
from time import monotonic

from samples import ROOT, Path, check, digest, np, read, save

if __name__ == "__main__":
    folder = ROOT / "ron-window"
    start = monotonic()
    check(folder, start)
    hashes = json.loads((folder / "samples.json").read_text())["hashes"]
    chunks = []
    for k in range(157261000, 157326536, 64):
        f = folder / f"{k}.raw"
        assert digest(f) == hashes[f.name]
        chunks.append(read(f, k, 64))
    orig = np.concatenate(chunks)[:, 0].astype(int)
    a = orig[orig[:, 17] > orig[:, 18]]
    wall = a[:, 0] + 157260000
    binary = ROOT / "ron-window-bin/pass"
    r = subprocess.check_output(
        [binary],
        input="".join(f"{k}\n" for k in wall),
        text=True,
        timeout=check(folder, start),
    )
    y = np.loadtxt(io.StringIO(r), dtype=int)
    assert np.array_equal(y[:, 0], wall) and np.array_equal(y[:, 1:3], a[:, [1, 17]])
    assert np.array_equal(y[:, 3], a[:, 17] - a[:, 18])
    assert np.array_equal(y[:, 8:13], a[:, 25:30])
    out = {
        "training_only": True,
        "binary": digest(binary),
        "source": digest(folder / "samples.json"),
        "columns": [
            "seed",
            "seat",
            "offers",
            "declined",
            "first_left",
            "opening",
            "immediate_net",
            "immediate_high",
            "original_net",
            "win",
            "big_ron",
            "big_self",
            "deal",
        ],
        "rows": y.tolist(),
        "totals": y[:, 5:].sum(0).tolist(),
        "positions": len(y),
        "declined": int(y[:, 3].sum()),
        "change_per_wall": float((y[:, 6] - y[:, 8]).sum() / len(orig)),
    }
    save(Path("brain/evidence/b15/ron-window/declines.json"), out)
    print(out["positions"], out["declined"], out["totals"], out["change_per_wall"])
