"""Match the complete softmax decisions between the CPU trainer and the game."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from fit_actor import forward, read, save


def check(binary, version):
    root = Path("build/b15")
    a, begin = read(root / "actor-probe.raw", 147950000, 128)
    out = root / "actor-replay.raw"
    subprocess.run(
        [binary, root / "actor-probe.raw", out, str(version)], check=True, timeout=120
    )
    cpp = np.fromfile(out, "f").reshape(-1, 8)
    if version in [844, 845]:
        i = (version - 843) * 2
        path = f"distinct-r{i}/csDistinct{i}.json"
    elif version in [817, 818, 819]:
        i = (version - 816) * 2
        path = f"constrained-r{i}/csAdaptive{i}.json"
    elif version in [786, 787]:
        i = 1 if version == 786 else 4
        path = f"actor-pair{i}/csActorPair{i}.json"
    elif version in [781, 782]:
        path = "actor-il/csActor.json" if version == 781 else "actor-rl/csActorRL.json"
    else:
        i = {783: 2, 784: 4, 785: 8}[version]
        path = f"actor-rl{i}/csActorRL{i}.json"
    model = json.loads((root / path).read_text())
    network = [np.asarray(p, "f") for p in model["weights"]]
    py = forward(a[:, :224], network)[2]
    diff = abs(cpp - py).max()
    for i in begin:
        group = slice(i, i + int(a[i, 227]))
        if cpp[group, 0].argmax() != py[group, 0].argmax():
            raise ValueError("legal choice mismatch")
    if not diff < 0.001:
        raise ValueError("prediction mismatch")
    stats = {
        "legal": len(py),
        "decisions": len(begin),
        "max_abs_error": float(diff),
        "same_choice": True,
    }
    save(Path(f"brain/evidence/b15/parity/actor-{version}.json"), stats)
    print(stats)


if __name__ == "__main__":
    for version in [781, 782, 783, 784, 785, 786, 787]:
        check(Path(sys.argv[1]), version)
