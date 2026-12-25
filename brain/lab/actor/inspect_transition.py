"""Describe held-out action switches with standard errors clustered by simulation wall."""

import json
from pathlib import Path

import numpy as np
from fit_transition import POINTS, digest, forward, prob, save


def inspect(folder):
    model = json.loads((folder / "csTransition.json").read_text())
    weights = [np.asarray(p, "f") for p in model["weights"]]
    manifest = json.loads((folder / "samples.json").read_text())["hashes"]
    data = []
    for first in range(153138000, 153140000, 250):
        path = folder / f"{first}.raw"
        assert digest(path) == manifest[path.name]
        data.append(np.fromfile(path, "f").reshape(-1, 496))
    a = np.concatenate(data)
    groups = a[:, 448].astype(int) - 38000
    assert groups.min() >= 0 and groups.max() < 2000 and np.all(a[:, 457] == 1)
    z = prob(forward(a[:, :448].reshape(-1, 224), weights)[2])
    p = (z[1::2] - z[::2]) @ POINTS
    delta = a[:, 488:] - a[:, 480:488]
    actual = delta @ POINTS
    target = (a[:, 472:480] - a[:, 464:472]) @ POINTS
    discard = (a[:, 454] == 1) & (a[:, 455] == 1)
    cells = {
        "all": np.ones(len(a), bool),
        "discard": discard,
        "discard_early": discard & (a[:, 456] > 36),
        "discard_late": discard & (a[:, 456] <= 36),
        "claim_to_pass": np.isin(a[:, 454], [2, 3]) & (a[:, 455] == 0),
        "pass_to_claim": (a[:, 454] == 0) & np.isin(a[:, 455], [2, 3]),
        "other": ~discard & (a[:, 454] != 0) & (a[:, 455] != 0),
    }

    def assess(g):
        if not g.any():
            return {"rows": 0}
        w = groups[g]
        diff = actual[g]
        rem = np.bincount(w, weights=diff - diff.mean(dtype="d"), minlength=2000)
        return {
            "rows": len(w),
            "walls": len(np.unique(w)),
            "predicted": float(p[g].mean()),
            "next": float(target[g].mean()),
            "actual": float(diff.mean()),
            "se": float(np.linalg.norm(rem) / len(w) * np.sqrt(2000 / 1999)),
            "event_change": delta[g].sum(0).astype(int).tolist(),
        }

    info = {k: assess(g & (p > 0.1)) for k, g in cells.items()}
    save(folder / "switches.json", info)
    for k, row in info.items():
        print(k, row["rows"], row.get("actual"), row.get("se"), row.get("event_change"))


if __name__ == "__main__":
    inspect(Path("build/b15/transitions"))
