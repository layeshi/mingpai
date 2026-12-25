"""Compare predictions against the original response using untouched raw payouts."""

import json
from pathlib import Path

from fit_control import adjust, load
from train_balance import digest, np, save


def check(folder):
    model = json.loads((folder / "csClaimValue.json").read_text())
    train, held = load(folder)
    if not np.isin(held[:, 200], [0, 1]).all() or not np.array_equal(
        held[:, 223], held[:, 224]
    ):
        raise ValueError("reaction indicators")
    adjusted = adjust(held, np.asarray(model["controls"]))
    reports = []
    for k, record in enumerate(model["models"]):
        idx = held[:, 224] == (k >= 3)
        g = model["groups"][k // 3]
        if g["train"] != (train[:, 224] == (k >= 3)).sum() or g["held"] != idx.sum():
            raise ValueError("unexpected fold")
        x = held[idx, :256].copy()
        calls = x[:, 200] == 0
        x[:, 224] = 1
        q = x @ np.asarray(record["weights"]).T
        score = q @ np.array([1, 0.9, 1.75, -3, -0.2, 0, 0, 0])
        change = (score > 0).astype(int) - calls.astype(int)
        raw = (change[:, None] * held[idx, 256:264]).mean(0)
        corrected = (change[:, None] * adjusted[idx]).mean(0)
        reports.append(
            {
                "index": k,
                "rows": int(idx.sum()),
                "parent_calls": int(calls.sum()),
                "added_calls": int((change > 0).sum()),
                "cancelled_calls": int((change < 0).sum()),
                "delta_vs_parent": raw.tolist(),
                "adjusted_delta_vs_parent": corrected.tolist(),
            }
        )
        print(
            k,
            int(idx.sum()),
            int((change != 0).sum()),
            raw[:5].round(5),
            corrected[:5].round(5),
        )
    save(
        folder / "held-vs-parent.json",
        {"model": digest(folder / "csClaimValue.json"), "reports": reports},
    )


if __name__ == "__main__":
    check(Path("build/b15/claim-value"))
