"""Compare the two strategies that differ only in whether a chow is taken."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "actor"))
from claim_reward.screen import arm, designs, parent
from compare_parents import verify
from income import amounts, digest, gzip, np, parse, read, save


def paired(root):
    folder = root / "claim-reward-test"
    meta = read(folder / "comparison.json")
    assert (
        meta["items"] == designs()
        and meta["first"] == 184180000
        and meta["rule"] == "cs"
        and meta["count"] == 16384
    )
    for j, (name, ref) in enumerate(
        [("parity", parent()), ("prior", arm()), ("opening", [6, 3] + [0] * 21 + [815])]
    ):
        verify(root, "claim-reward-" + name, meta["binary"], [ref, designs()[j]])
    raw = []
    for j in [2, 3]:
        p = folder / f"cs-candidate-{j}.tsv.gz"
        assert digest(p) == meta["tables"][p.name]
        a = np.asarray(
            parse(gzip.decompress(p.read_bytes()), meta["first"], meta["count"])
        )
        assert np.all(a[:, 12:] < 500000) and np.array_equal(
            a[:, 2:9].mean(0), meta["rows"][j]
        )
        if j == 2:
            anchor = a
        else:
            assert np.array_equal(anchor[:, [0, 1, 9]], a[:, [0, 1, 9]])
            different = int(np.count_nonzero(anchor[:, 2] != a[:, 2]))
        income, r = amounts(a)
        cols = {
            k: r[k]
            for k in (
                "net",
                "win",
                "high",
                "deal",
                "cost",
                "big_self",
                "big_ron",
                "small_self",
                "small_ron",
                "plain",
                "bird",
            )
        }
        cols.update({"points_" + k: v for k, v in income.items()})
        raw.append(np.column_stack(list(cols.values())))
    d = raw[1] - raw[0]
    rng = np.random.default_rng(160432)
    draws = []
    for _ in range(100):
        idx = rng.integers(len(d), size=(50, len(d)))
        weights = np.stack([np.bincount(j, minlength=len(d)) for j in idx]).astype("d")
        draws.append(weights @ d / len(d))
    ci = np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0).T
    gate = read(folder / "milestones.json")["arms"][3]
    x = d.mean(0)
    result = {
        "development_only": True,
        "unit": "wall",
        "seed": 160432,
        "resamples": 5000,
        "net_changed": different,
        "columns": list(cols),
        "means": [u.mean(0).tolist() for u in raw],
        "delta": x.tolist(),
        "intervals": ci.tolist(),
        "retest": bool(
            gate["near"]
            or gate["formal_measured"]
            or (x[0] > 0 and x[2] > 0 and x[3] <= 0 and raw[1][:, 1].mean() >= 0.35)
        ),
    }
    save(folder / "effect.json", result)
    print(different, result["retest"], np.round(np.column_stack([x, ci])[:5], 6))


if __name__ == "__main__":
    paired(Path("brain/evidence/b15"))
