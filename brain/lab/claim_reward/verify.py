"""Check the deployed grouping and decision on every held-out disagreement."""

import json
import subprocess
import sys
from pathlib import Path

from fit import MARGIN, ROOT, SPEC, features, np, parts, save

if __name__ == "__main__":
    _, h = parts(ROOT / "claim-reward")
    b = ROOT / "claim-reward-bin"
    src = b / "held-input.raw"
    out = b / "held-output.raw"
    h[:, [515, 516, 519]].tofile(src)
    subprocess.run([Path(sys.argv[1]), src, out], check=True, timeout=60)
    rows = np.fromfile(out, "d").reshape(-1, 2)
    _, g = features(h)
    assert np.array_equal(g, rows[:, 0])
    w = json.loads((ROOT / "claim-reward/model.json").read_text())["models"][1]["table"]
    q = np.asarray(w)[g] @ SPEC[1]
    err = float(np.max(np.abs(q - rows[:, 1])))
    assert err < 1.0e-5 and np.array_equal(q > MARGIN, rows[:, 1] > MARGIN)
    assert len(q) == 4974 and (q > MARGIN).sum() == 150
    doc = {"positions": len(q), "changes": int((q > MARGIN).sum()), "max_error": err}
    save(Path("brain/evidence/b15/parity/claim-reward.json"), doc)
    print(doc)
