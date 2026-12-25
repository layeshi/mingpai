"""Export the sole qualifying response table, preserving its original grouping."""

import json
from pathlib import Path

from samples import ROOT, digest, np, save


def export():
    folder = Path("brain/evidence/b15/claim-reward")
    report = json.loads((folder / "fit.json").read_text())
    model = json.loads((folder / "model.json").read_text())
    assert report["advance"] == [[2, 1, 1]]
    assert report["model"] == digest(folder / "model.json")
    assert (
        model["source"]
        == digest(folder / "samples.json")
        == digest(ROOT / "claim-reward/samples.json")
    )
    m = model["models"][1]
    w = np.asarray(m["table"])
    assert m["branch"] == 2 and w.shape == (10, 12) and np.isfinite(w).all()
    assert np.flatnonzero(w @ report["preferences"][1] > 0.06).tolist() == [1]
    save(
        folder / "csHighClaim.json",
        {"models": [{"weights": w.tolist()}], "source": report["model"], "branch": 2},
    )
    lines = ["constexpr float csHighClaim[1][10][12] = {", "{"]
    for row in w:
        lines.append("{" + ",".join(f"{v:.8e}f" for v in row) + "},")
    lines.extend(["},", "};"])
    Path("brain/src/csHighClaim.inc").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    export()
