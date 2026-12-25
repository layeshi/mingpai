"""Reproduce the C++ suit estimates in the experiment folder."""

import json

from samples import ROOT, Path

if __name__ == "__main__":
    folder = ROOT / "suit-choice"
    assert json.loads((folder / "fit.json").read_text())["advance"] == list(range(9))
    models = json.loads((folder / "model.json").read_text())["models"]
    assert len(models) == 2
    lines = ["constexpr float csSuitChoice[2][12][289] = {"]
    for item in models:
        lines.append("{")
        assert len(item["weights"]) == 12
        for row in item["weights"]:
            assert len(row) == 289
            lines.append("{" + ",".join(f"{z:.8e}f" for z in row) + "},")
        lines.append("},")
    lines.append("};")
    Path("brain/src/csSuitChoice.inc").write_text("\n".join(lines) + "\n")
