"""Account for each component of the paired gain vs 762 on development walls."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "actor"))
from compare_parents import verify
from compound.screen import arm, designs, parent
from income import amounts, digest, gzip, np, parse, read, save


def load(root, tag, prefix, items):
    folder = root / tag
    m = read(folder / "comparison.json")
    assert m["rule"] == "cs" and m["items"] == items
    assert (folder / "recheck.json").is_file()
    verify(root, prefix + "-parity", m["binary"], [parent(), items[0]])
    verify(root, prefix + "-prior", m["binary"], [arm(), items[1]])
    first, n = m["first"], m["count"]
    assert 180000000 <= first < first + n <= 200000000
    data = []
    for j, reported in enumerate(m["rows"]):
        p = folder / f"cs-candidate-{j}.tsv.gz"
        assert digest(p) == m["tables"][p.name]
        a = np.asarray(parse(gzip.decompress(p.read_bytes()), first, n))
        assert np.array_equal(a[:, 2:9].mean(0), reported)
        assert np.all(a[:, 12:] < 500000)
        if not j:
            base = a
        assert np.array_equal(a[:, :2], base[:, :2])
        money, d = amounts(a)
        columns = {
            key: d[key]
            for key in (
                "net",
                "win",
                "deal",
                "high",
                "plain",
                "bird",
                "big_self",
                "big_ron",
            )
        }
        columns.update({"points_" + k: y for k, y in money.items()})
        columns["ron"] = money["small_ron"] + money["big_ron"]
        columns["self"] = money["small_self"] + money["big_self"]
        columns["liability"] = money["deal_small"] + money["deal_big"]
        columns["paid_self"] = money["paid_self_small"] + money["paid_self_big"]
        assert np.array_equal(
            sum(
                columns[k]
                for k in ["ron", "self", "liability", "paid_self", "points_opening"]
            ),
            d["net"],
        )
        data.append(np.column_stack(list(columns.values())))
    return (
        list(columns),
        np.stack(data, axis=1),
        {k: m[k] for k in ("binary", "first", "count", "tables")},
    )


def report(root, expanded, prefix="compound", factory=designs):
    items = factory()
    version = str(items[0][-1])
    assert len(items) == 4 and all(str(row[-1]) == version for row in items)
    groups = [prefix + "-test"] + [prefix + "-large"] * expanded
    parts = [load(root, t, prefix, items) for t in groups]
    keys = parts[0][0]
    seen = set()
    for names, _, m in parts:
        assert keys == names and m["binary"] == parts[0][-1]["binary"]
        walls = range(m["first"], m["first"] + m["count"])
        assert seen.isdisjoint(walls)
        seen.update(walls)
    if expanded:
        # Keep the independent second development batch separate from selection.
        parts = parts[1:]
    a = parts[0][1]
    delta = a[:, 2:] - a[:, :1]
    rng = np.random.default_rng(49058)
    # Reuse the wall resamples across both plans and all score components.
    reps = []
    for _ in range(100):
        idx = rng.integers(len(a), size=(50, len(a)))
        reps.append(
            np.stack([v[idx].mean(1) for v in delta.reshape(len(a), -1).T], axis=1)
        )
    ci = np.percentile(np.concatenate(reps), [2.5, 97.5], axis=0).T.reshape(
        2, len(keys), 2
    )
    doc = {
        "development_only": True,
        "games_each": 4 * len(a),
        "resamples": 5000,
        "seed": 49058,
        "unit": "wall",
        "arms": ["762", "794", version + "-2", version + "-3"],
        "source": parts[0][2],
        "columns": keys,
        "means": a.mean(0).tolist(),
        f"delta_{version}_vs_762": delta.mean(0).tolist(),
        "intervals": ci.tolist(),
    }
    save(root / groups[-1] / "payoffs.json", doc)
    for k in [
        "net",
        "plain",
        "bird",
        "ron",
        "self",
        "liability",
        "paid_self",
        "points_big_self",
        "points_big_ron",
    ]:
        i = keys.index(k)
        print(
            k, np.round(np.column_stack([delta[:, :, i].mean(0), ci[:, i]]), 6).tolist()
        )


if __name__ == "__main__":
    assert sys.argv[1:] in ([], ["--large"])
    report(Path("brain/evidence/b15"), bool(sys.argv[1:]))
