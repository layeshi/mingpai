"""Only export the accepted continuation comparison."""

import json

from samples import ROOT, Path, digest, save

if __name__ == "__main__":
    folder = ROOT / "switching"
    report = json.loads((folder / "fit.json").read_text())
    assert (
        report["advance"] == [3]
        and report["held"][3]["mode"] == 1
        and report["held"][3]["spec"] == 0
    )
    item = json.loads((folder / "model.json").read_text())["models"][1]
    save(
        Path("brain/evidence/b15/switching/csSwitching.json"),
        {"models": [item], "source": digest(folder / "model.json"), "index": 1},
    )
    lines = ["constexpr float csSwitching[1][9][513] = {", "{"]
    assert len(item["weights"]) == 9
    for row in item["weights"]:
        assert len(row) == 513
        lines.append("{" + ",".join(f"{z:.8e}f" for z in row) + "},")
    lines.extend(["},", "};"])
    Path("brain/src/csSwitching.inc").write_text("\n".join(lines) + "\n")
