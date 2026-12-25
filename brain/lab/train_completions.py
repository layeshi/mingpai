"""Compare public hand-completion counts on identical risk examples and labels."""

import json
import sys
import time
from pathlib import Path

import numpy as np
from fit_threat import fit
from train_balance import check, digest, generate, save
from train_regional import ROOT


def replay(binary, rule):
    start = time.monotonic()
    root = Path("build/b15")
    old = root / ("joint-" + rule)
    folder = root / ("completions-" + rule)
    before = json.loads((old / "samples.json").read_text())["hashes"]
    generate(
        binary,
        ["shapes", rule],
        122000000 if rule == "sc" else 123000000,
        144000,
        2000,
        folder,
        start,
    )
    after = json.loads((folder / "samples.json").read_text())["hashes"]
    if before.keys() != after.keys():
        raise ValueError("file names")
    keep = np.ones(200, bool)
    for j in range(3):
        keep[60 * j + 23 : 60 * j + 41] = False
    count = active = 0
    for k in before:
        check(folder, start)
        if digest(old / k) != before[k] or digest(folder / k) != after[k]:
            raise ValueError(k)
        a = np.fromfile(old / k, "f").reshape(-1, 200)
        b = np.fromfile(folder / k, "f").reshape(-1, 200)
        if not np.array_equal(a[:, keep], b[:, keep]) or not np.isfinite(b).all():
            raise ValueError("base data or outcome changed: " + k)
        count += len(a)
        active += int((b[:, [23, 83, 143]].sum(1) > 0).sum())
    print("same", count, active, int(keep.sum()), flush=True)
    save(
        folder / "replay.json",
        {"rows": count, "active": active, "identical": int(keep.sum()), "labels": 8},
    )
    fit(folder, rule + "ShapesJoint", folder / "model")
    compare(rule, folder)


def compare(rule, folder):
    raw = []
    for k in sorted(json.loads((folder / "samples.json").read_text())["hashes"])[-2:]:
        raw.append(np.fromfile(folder / k, "f").reshape(-1, 200))
    a = np.vstack(raw)
    m = json.loads((folder / "model" / (rule + "ShapesJoint.json")).read_text())
    w, b, u, c, v, d = [np.array(q, "f") for q in m["weights"]]
    y = np.maximum(np.maximum(a[:, :192] @ w + b, 0) @ u + c, 0) @ v + d
    y[:, :6] = 1 / (1 + np.exp(-np.clip(y[:, :6], -35, 35)))
    z = a[:, 192:]
    original = json.loads(
        (ROOT / "evidence/b15" / ("joint-" + rule) / "calibration.json").read_text()
    )
    assert len(a) == m["development_rows"] == original["rows"]
    truth = np.column_stack((z[:, 0], z[:, 1], 6 * z[:, 6]))
    pred = np.column_stack(
        (
            y[:, 0],
            y[:, 1],
            y[:, 0]
            + (y[:, 1] + 2 * y[:, 2] + y[:, 5] if rule == "sc" else 5 * y[:, 1]),
        )
    )
    report = {}
    for label, mask in [
        ("all", np.ones(len(a), bool)),
        ("late", a[:, 180] <= 0.25),
        ("scored_moves", a[:, 189] == 0),
    ]:
        assert int(mask.sum()) == original[label]["n"]
        report[label] = {
            "old": original[label]["from_classes"]["mse"],
            "new": ((pred[mask] - truth[mask]) ** 2).mean(0, dtype="d").tolist(),
            "count": int(mask.sum()),
        }
    print(rule, report, flush=True)
    save(folder / "calibration.json", report)


if __name__ == "__main__":
    assert sys.argv[2] in ("cs", "sc")
    replay(Path(sys.argv[1]), sys.argv[2])
