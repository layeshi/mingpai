"""Export only the trained defensive comparison that passed both held-out tests."""

import json
from pathlib import Path

from samples import ROOT, digest, save


def export():
    src = Path("brain/evidence/b15/replicas")
    doc = json.loads((src / "fit.json").read_text())
    assert doc["advance"] == [[4, 1, 0], [4, 1, 1]]
    assert digest(src / "model.json") == doc["model"]
    data = json.loads((src / "model.json").read_text())
    assert (
        data["input"]
        == digest(ROOT / "replicas/samples.json")
        == digest(src / "samples.json")
    )
    m = data["models"][4]
    assert m["scope"] == 1 and m["residual"] is False
    rows = m["weights"]
    assert len(rows) == 8 and all(len(r) == 270 for r in rows)
    save(src / "csReplicas.json", {"models": [m], "source": doc["model"], "index": 4})
    lines = ["constexpr float csReplicas[1][8][270] = {", "{"]
    for r in rows:
        lines.append("{" + ",".join(f"{z:.8e}f" for z in r) + "},")
    lines += ["},", "};"]
    Path("brain/src/csReplicas.inc").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    export()
