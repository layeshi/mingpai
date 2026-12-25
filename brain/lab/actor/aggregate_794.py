"""Matched-control pools for 794 over the prespecified development blocks."""

import sys

from payments import Path, digest, gzip, np, parse, read, save
from screen_transition import arm
from verify_balance import gates

BATCHES = [
    ("transition-test", 2, None),
    ("release-test", 1, None),
    ("table-fresh-test", 1, "table-fresh"),
    ("position-test", 1, "position"),
    ("position-repeat", 0, "position"),
    ("futures-test", 1, None),
    ("window-test", 1, "window"),
]


TEN = BATCHES + [
    ("continue-win-test", 0, "continue-win"),
    ("suit-choice-test", 0, "suit-choice"),
    ("suit-choice-repeat", 0, "suit-choice"),
]


def pool(root, batches=BATCHES):
    parts = []
    records = []
    seen = set()
    for name, i, proof in batches:
        folder = root / name
        m = read(folder / "comparison.json")
        first, count = m["first"], m["count"]
        assert m["rule"] == "cs" and 180000000 <= first < first + count <= 200000000
        assert seen.isdisjoint(range(first, first + count))
        seen.update(range(first, first + count))
        candidate = m["items"][i]
        if proof:
            suffix = "-parity" if proof in ("continue-win", "suit-choice") else "-prior"
            p = read(root / (proof + suffix) / "same.json")
            assert p["items"] == [arm(), candidate] and p["rule"] == "cs"
            assert m["binary"] == p["binary"] and p["identical_non_timing_columns"] == [
                0,
                1,
            ]
            assert p["check_games"] == 192
        else:
            assert candidate == arm()
        paths = [
            folder / f"cs-candidate-{i}.tsv.gz",
            folder / "reference/cs-base-B13.tsv.gz",
            folder / "reference/cs-base-B14.tsv.gz",
        ]
        assert digest(paths[0]) == m["tables"][paths[0].name]
        batch = [
            np.asarray(parse(gzip.decompress(f.read_bytes()), first, count))
            for f in paths
        ]
        assert all(np.array_equal(q[:, :2], batch[0][:, :2]) for q in batch)
        assert np.array_equal(batch[0][:, 2:9].mean(0), m["rows"][i])
        assert all((q[:, 12:] < 500000).all() for q in batch)
        table = (
            np.stack([q[:, 2:7] for q in batch], axis=1).reshape(count, 4, 3, 5).mean(1)
        )
        records.append(table)
        parts.append(
            {
                "name": name,
                "index": i,
                "proof": proof,
                "first": first,
                "count": count,
                "digests": [digest(f) for f in paths],
                "means": table.mean(0).tolist(),
            }
        )
    raw = np.concatenate(records)
    cols = ["net", "win", "deal_in", "cost", "high"]
    row = {}
    for i, key in enumerate(["balance", "B13", "B14"]):
        row[key] = {
            "games": 4 * len(raw),
            "totals": dict(
                zip(cols, (raw[:, i].sum(0) * 4).astype(int).tolist(), strict=True)
            ),
        }

    def metrics(q):
        return np.r_[q[0], q[0, 0] / q[2, 0] - 1, q[0, 2:4] - q[1, 2:4]]

    rng = np.random.default_rng(1515)
    a = raw.reshape(len(raw), -1)
    vals = []
    for _ in range(100):
        idx = rng.integers(len(raw), size=(50, len(raw)))
        r = np.stack([v[idx].mean(1) for v in a.T], axis=1).reshape(-1, 3, 5)
        vals.extend(metrics(q) for q in r)
    ci = np.percentile(vals, [2.5, 97.5], axis=0).T
    return {
        "development_only": True,
        "order": ["794", "B13", "B14"],
        "games": len(raw) * 4,
        "parts": parts,
        "means": raw.mean(0).tolist(),
        "checks": gates("cs", row),
        "columns": cols + ["gain", "deal_delta", "cost_delta"],
        "estimate": metrics(raw.mean(0)).tolist(),
        "seed": 1515,
        "draws": len(vals),
        "intervals": ci.tolist(),
    }


if __name__ == "__main__":
    root = Path("brain/evidence/b15")
    assert sys.argv[1:] in ([], ["--ten"])
    extended = bool(sys.argv[1:])
    report = pool(root, TEN if extended else BATCHES)
    if extended:
        assert report["games"] == 262144
    save(root / ("fixed-794-ten.json" if extended else "fixed-794-seven.json"), report)
    for k in ["games", "means", "checks", "estimate", "intervals"]:
        print(k, report[k])
