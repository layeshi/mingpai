"""Compare the opportunity model at every valid tile in the pilot."""

import json
import subprocess
import sys
from pathlib import Path

from fit import ROOT, forward, inputs, np, save
from samples import read

if __name__ == "__main__":
    folder = ROOT / "pung-window-bin"
    source = folder / "probe1.raw"
    out = folder / "prediction.raw"
    subprocess.run([Path(sys.argv[1]), source, out], timeout=60, check=True)
    batch = inputs(read(source, 154160000, 128))
    model = json.loads(
        Path("brain/evidence/b15/pung-window/csPungWindow.json").read_text()
    )
    y, _ = forward(batch, [np.array(t, "f") for t in model["weights"]])
    actual = np.fromfile(out, "f").reshape(-1, 27, 6)[batch[1], batch[2]]
    err = float(np.abs(y - actual).max())
    assert err < 0.0001
    report = {"actions": len(y), "max_error": err}
    save(Path("brain/evidence/b15/parity/window.json"), report)
    print(report)
