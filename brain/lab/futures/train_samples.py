"""Create the full paired experiment only when the prespecified pilot checks pass."""

import json
import sys
from pathlib import Path
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from futures.collect import ROOT, check, describe, digest, generate, load, save


def ready(folder):
    p = json.loads((folder / "report.json").read_text())
    assert p["plain"]["between"] > 0
    for metric in ["net", "plain"]:
        r = p[metric]
        assert 0 < r["four"] < 0.5 * r["one"]
    binary = ROOT / "futures-bin/collect"
    for tag in ["a", "b"]:
        path = ROOT / ("futures-pilot-" + tag) / "plan.json"
        assert json.loads(path.read_text())["binary"] == digest(binary)
    return binary


def parts(a):
    split = a[:, 224] >= 40480
    assert split.any() and not split.all()
    assert (split[1:] >= split[:-1]).all()
    return a[~split], a[split]


if __name__ == "__main__":
    start = monotonic()
    folder = ROOT / "futures-train"
    check(folder, start)
    binary = ready(ROOT / "futures-pilot")
    generate(binary, [], 154120000, 24576, 32, folder, start, workers=8)
    check(folder, start)
    train, held = parts(load(folder))
    out = {
        "first_held": 154140480,
        "train": describe(train),
        "held": describe(held),
        "seconds": monotonic() - start,
    }
    check(folder, start)
    save(folder / "overview.json", out)
    print(out)
