"""Compare raw logits and masked top choices for 16 deterministic MCR draws."""

import hashlib
import json
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
from weights import check

src, model, binary, android = map(Path, sys.argv[1:])
for f in ("numpy_resfused.py", "kdens_s2_fp16.npz"):
    assert hashlib.sha256((src / f).read_bytes()).hexdigest() == check["HASHES"][f]
net = runpy.run_path(str(src / "numpy_resfused.py"))["NumpyResFused"](
    src / "kdens_s2_fp16.npz"
)
report = {}
for bits in (16, 8):
    name = f"s2-{bits}.bin"
    host = subprocess.check_output([binary, model / name], text=True).splitlines()
    device = (android / (name + ".txt")).read_text().splitlines()
    assert len(device) == len(host) == 16
    for label, rows in [("host", host), ("android", device)]:
        errors = []
        agree = 0
        for a, b in zip(host, rows):
            assert a.split()[:2] == b.split()[:2]
            x, mask, *scores = b.split()
            z = net.logits(
                np.array(list(x), dtype=np.float32).reshape(38, 4, 9), np.ones(235)
            )
            scores = np.array(scores, dtype=float)
            valid = list(map(int, mask.strip(",").split(",")))
            agree += int(z[valid].argmax() == scores[valid].argmax())
            errors.append(abs(z - scores))
        report[label + str(bits)] = {
            "matches": agree,
            "n": len(rows),
            "max": float(np.max(errors)),
            "mae": float(np.mean(errors)),
        }
print(json.dumps(report, indent=2))
