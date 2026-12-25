"""Compare forecasts with the actual arbitration at held-out discard decisions."""

from pathlib import Path
import json
import sys
import numpy as np
from train_regional import save, digest, ROOT


def assess(rule):
    src = Path("build/b15") / ("joint-" + rule)
    folder = ROOT / "evidence/b15" / src.name
    files = json.loads((folder / "samples.json").read_text())["hashes"]
    blocks = []
    for name in sorted(files)[-2:]:
        p = src / name
        if digest(p) != files[name]:
            raise ValueError(p)
        blocks.append(np.fromfile(p, "f").reshape(-1, 200))
    data = np.vstack(blocks)
    model = json.loads((folder / (rule + "Joint.json")).read_text())
    w, b, u, c, r, d = [np.array(x, "f") for x in model["weights"]]
    z = np.maximum(np.maximum(data[:, :192] @ w + b, 0) @ u + c, 0) @ r + d
    z[:, :6] = 1 / (1 + np.exp(-z[:, :6].clip(-40, 40)))
    orig = sum(data[:, i : i + 3] for i in (0, 60, 120))
    target = data[:, 192:]
    actual = np.column_stack((target[:, 0], target[:, 1], 6 * target[:, 6]))
    old = np.column_stack(
        (
            orig[:, 0],
            orig[:, 1],
            orig[:, 0]
            + (orig[:, 1] + 2 * orig[:, 2] if rule == "sc" else 5 * orig[:, 1]),
        )
    )
    current = np.column_stack((z[:, 0], z[:, 1], np.maximum(0, 6 * z[:, 6])))
    classified = current.copy()
    classified[:, 2] = z[:, 0] + (
        z[:, 1] + 2 * z[:, 2] + z[:, 5] if rule == "sc" else 5 * z[:, 1]
    )
    result = dict(
        epoch=model["epoch"],
        rows=len(data),
        metrics=["deal_in", "high_payment", "cost_excluding_birds"],
    )
    assert len(data) == model["development_rows"]
    for name, mask in [
        ("all", np.ones(len(data), dtype=bool)),
        ("scored_moves", data[:, 189] == 0),
        ("late", data[:, 180] <= 0.25),
        ("after_claim", data[:, 190] > 0),
    ]:
        if not mask.any():
            continue
        info = dict(n=int(mask.sum()), truth=actual[mask].mean(0, dtype="d").tolist())
        for mode, prob in [
            ("previous", old),
            ("joint", current),
            ("from_classes", classified),
        ]:
            info[mode] = dict(
                mean=prob[mask].mean(0, dtype="d").tolist(),
                mse=((prob[mask] - actual[mask]) ** 2).mean(0, dtype="d").tolist(),
            )
        result[name] = info
    save(folder / "calibration.json", result)
    print(rule, result["all"])


if __name__ == "__main__":
    assess(sys.argv[1])
