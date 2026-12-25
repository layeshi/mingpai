"""Export both ordinary and big-hand conditional regressions."""

import json

from samples import ROOT, Path, save

if __name__ == "__main__":
    src = ROOT / "continue-win"
    assert json.loads((src / "fit.json").read_text())["advance"] == [0]
    raw = json.loads((src / "model.json").read_text())
    models = [{"weights": m} for m in raw["parameters"]]
    lines = ["constexpr float csContinueWin[2][9][289] = {"]
    for item in models:
        lines.append("{")
        for row in item["weights"]:
            lines.append("{" + ",".join(f"{z:.8e}f" for z in row) + "},")
        lines.append("},")
    lines.append("};")
    save(
        Path("brain/evidence/b15/continue-win/csContinueWin.json"),
        {"source": raw["source"], "models": models},
    )
    Path("brain/src/csContinueWin.inc").write_text("\n".join(lines) + "\n")
