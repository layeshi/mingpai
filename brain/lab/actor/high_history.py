"""Count the prespecified complete historical Changsha screens before the reward sweep."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bellman.milestones import assess
from train_regional import digest, save


def count(root):
    rows = []
    batches = []
    for path in sorted(root.glob("*/recheck.json")):
        comparison = path.with_name("comparison.json")
        if not comparison.is_file():
            continue
        m = json.loads(comparison.read_text())
        if m["rule"] != "cs" or m["first"] >= 184099800:
            continue
        assert 180000000 <= m["first"] and m["first"] + m["count"] <= 184099800
        r = json.loads(path.read_text())
        checks = assess(r)
        assert r["development_only"] and len(m["items"]) == len(r["arms"])
        batches.append(
            {
                "name": path.parent.name,
                "recheck": digest(path),
                "first": m["first"],
                "walls": m["count"],
                "arms": len(r["arms"]),
            }
        )
        for a, b in zip(r["arms"], checks["arms"], strict=True):
            assert (
                a["games"] == 4 * m["count"] and a["weights"] == m["items"][a["index"]]
            )
            rows.append((path.parent.name, a, b))

    def group(n):
        usable = [row for row in rows if row[1]["games"] >= n]
        return {
            "arms": len(usable),
            "batches": len({row[0] for row in usable}),
            "unique_vectors": len({tuple(row[1]["weights"]) for row in usable}),
            "high": [[p, a["index"]] for p, a, b in usable if a["checks"]["high"]],
            "near": [[p, a["index"]] for p, a, b in usable if b["near"]],
            "advanced": [[p, a["index"]] for p, a, b in usable if b["advanced"]],
            "formal": [[p, a["index"]] for p, a, b in usable if b["formal_measured"]],
            "win_and_defense": sum(
                all(a["checks"][k] for k in ("win", "deal_in", "defense"))
                for p, a, b in usable
            ),
        }

    return {
        "development_only": True,
        "first_excluded": 184099800,
        "batches": batches,
        "counts": {str(n): group(n) for n in (0, 16384, 32768, 65536)},
    }


if __name__ == "__main__":
    root = Path("brain/evidence/b15")
    report = count(root)
    save(root / "before-high-reward.json", report)
    for k, r in report["counts"].items():
        print(
            k,
            r["arms"],
            r["batches"],
            r["unique_vectors"],
            r["win_and_defense"],
            len(r["high"]),
            len(r["near"]),
            len(r["advanced"]),
            len(r["formal"]),
        )
