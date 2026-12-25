"""Measure marginal policy effects while preserving all four seats of each wall."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "actor"))

from compare_parents import verify
from income import amounts, digest, gzip, np, parse, read, save
from reward_parts.screen import arm, choices, parent


def run(root):
    folder = root / "reward-parts-test"
    m = read(folder / "comparison.json")
    assert (
        m["items"] == choices()
        and m["rule"] == "cs"
        and m["first"] == 184140000
        and m["count"] == 8192
    )
    for i, (label, reference) in enumerate(
        [("parity", parent()), ("prior", arm()), ("push", arm(high=1400))]
    ):
        verify(root, "reward-parts-" + label, m["binary"], [reference, choices()[i]])
    frames = []
    for k in range(len(choices())):
        path = folder / f"cs-candidate-{k}.tsv.gz"
        assert digest(path) == m["tables"][path.name]
        a = np.asarray(
            parse(gzip.decompress(path.read_bytes()), m["first"], m["count"])
        )
        assert np.array_equal(a[:, 2:9].mean(0), m["rows"][k]) and np.all(
            a[:, 12:] < 500000
        )
        if k == 0:
            original = a
        if k >= 3:
            assert np.array_equal(original[:, 9], a[:, 9])
        assert np.array_equal(original[:, :2], a[:, :2])
        payments, d = amounts(a)
        row = {
            name: d[name]
            for name in (
                "net",
                "win",
                "deal",
                "cost",
                "high",
                "big_self",
                "big_ron",
                "small_self",
                "small_ron",
                "plain",
                "bird",
            )
        }
        row.update({"income_" + key: v for key, v in payments.items()})
        frames.append(np.column_stack(list(row.values())))
    raw = np.stack(frames)
    arms = raw[3:]
    report = {
        "columns": list(row),
        "order": choices(),
        "development_only": True,
        "means": raw.mean(1).tolist(),
        "unit": "wall",
        "resamples": 5000,
        "seed": 312814,
    }
    effects = {}
    for bit, name in enumerate(["discard", "claim", "win"]):
        mask = np.arange(8) & (1 << bit) > 0
        # Each of the other two settings has weight 1/4 on this wall.
        effects[name] = (arms[mask] - arms[~mask]).mean(0)
    effects["all"] = arms[7] - arms[0]
    effects["base_start"] = arms[0] - raw[1]
    effects["high_start"] = arms[7] - raw[2]
    rng = np.random.default_rng(report["seed"])
    n = m["count"]
    x = np.stack(list(effects.values()), axis=1)
    flat = x.reshape(n, -1)
    draws = []
    for step in range(100):
        idx = rng.integers(n, size=(50, n))
        weights = np.stack([np.bincount(j, minlength=n) for j in idx]).astype("d")
        sim = (weights @ flat / n).reshape(50, x.shape[1], x.shape[2])
        if not step:
            assert np.array_equal(sim[0], x[idx[0]].mean(0))
        draws.append(sim)
    ci = np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0).transpose(1, 2, 0)
    for j, (name, d) in enumerate(effects.items()):
        report[name] = {
            "mean": d.mean(0).tolist(),
            "se": (d.std(0, ddof=1) / np.sqrt(n)).tolist(),
            "intervals": ci[j].tolist(),
        }
        print(name, np.round(d.mean(0)[:9], 6), np.round(ci[j, 0], 6))
    save(folder / "effects.json", report)


if __name__ == "__main__":
    run(Path("brain/evidence/b15"))
