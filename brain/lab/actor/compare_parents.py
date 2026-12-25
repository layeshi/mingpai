"""Reconcile all directly paired 762 and 794 results on disjoint development walls."""

from income import Path, amounts, digest, gzip, np, parse, read, save
from screen_transition import arm, parent

MATCHES = [
    ("transition-test", 2),
    ("release-test", 1),
    ("table-fresh-test", 1),
    ("position-test", 1),
    ("futures-test", 1),
    ("window-test", 1),
    ("bellman-test", 1),
    ("bellman-large", 1),
    ("switching-test", 1),
]


def verify(root, tag, binary, expected):
    p = read(root / tag / "same.json")
    assert p["binary"] == binary and p["rule"] == "cs" and p["items"] == expected
    assert p["identical_non_timing_columns"] == [0, 1] and p["check_games"] == 192


def check(root, matches=MATCHES, *, expanded=False, split_deals=False):
    walls = set()
    batches = []
    raw = []
    for folder, j in matches:
        base = root / folder
        m = read(base / "comparison.json")
        assert (base / "recheck.json").is_file()
        first, n = m["first"], m["count"]
        assert m["rule"] == "cs" and 180000000 <= first < first + n <= 200000000
        assert walls.isdisjoint(range(first, first + n))
        walls.update(range(first, first + n))
        prefix = folder.rsplit("-", 1)[0]
        if m["items"][0] != parent():
            verify(root, prefix + "-parity", m["binary"], [parent(), m["items"][0]])
        if arm() != m["items"][j]:
            verify(root, prefix + "-prior", m["binary"], [arm(), m["items"][j]])
        paths = [base / f"cs-candidate-{i}.tsv.gz" for i in [0, j]]
        assert all(m["tables"][p.name] == digest(p) for p in paths)
        paths.extend(base / "reference" / f"cs-base-B{k}.tsv.gz" for k in (13, 14))
        frames = np.stack(
            [
                np.asarray(parse(gzip.decompress(p.read_bytes()), first, n))
                for p in paths
            ]
        )
        assert (frames[:, :, 12:] < 500000).all() and np.array_equal(
            frames[:2, :, 2:9].mean(1), [m["rows"][i] for i in [0, j]]
        )
        assert np.all(frames[:, :, :2] == frames[0, :, :2])
        raw.append(frames)
        batches.append(
            {
                "folder": folder,
                "indices": [0, j],
                "first": first,
                "count": n,
                "hashes": [digest(p) for p in paths],
            }
        )
    a = np.concatenate(raw, axis=1)
    data = []
    for model in a:
        money, d = amounts(model)
        data.append(
            np.column_stack(
                [
                    d[k]
                    for k in [
                        "net",
                        "win",
                        "deal",
                        "cost",
                        "high",
                        "big_self",
                        "big_ron",
                        "small_self",
                        "small_ron",
                    ]
                ]
                + [
                    money["big_self"] + money["big_ron"],
                    money["small_self"] + money["small_ron"],
                    money["paid_self_small"] + money["paid_self_big"],
                ]
                + (
                    [
                        d["deal_small"],
                        d["deal_big"],
                        -money["deal_small"],
                        -money["deal_big"],
                    ]
                    if split_deals
                    else []
                )
            )
        )
    statistics = np.stack(data, axis=1)
    means = statistics.mean(0)
    delta = statistics[:, 0] - statistics[:, 1]
    if expanded:
        return batches, statistics
    rng = np.random.default_rng(154497)
    reps = []
    for _ in range(100):
        idx = rng.integers(len(delta), size=(50, len(delta)))
        reps.append(np.stack([x[idx].mean(1) for x in delta.T], axis=1))
    ci = np.percentile(np.concatenate(reps), [2.5, 97.5], axis=0).T
    cols = [
        "net",
        "win",
        "deal",
        "cost",
        "high",
        "big_self",
        "big_ron",
        "small_self",
        "small_ron",
        "high_income",
        "ordinary_income",
        "self_payments",
    ]
    return {
        "development_only": True,
        "parts": batches,
        "games": len(walls) * 4,
        "seed": 154497,
        "resamples": 5000,
        "order": ["762", "794", "B13", "B14"],
        "columns": cols,
        "means": means.tolist(),
        "delta_762_minus_794": delta.mean(0).tolist(),
        "intervals": ci.tolist(),
    }


if __name__ == "__main__":
    root = Path("brain/evidence/b15")
    d = check(root)
    save(root / "parents-paired.json", d)
    print(d["games"])
    print(np.round(d["means"], 6))
    for k, v, ci in zip(
        d["columns"], d["delta_762_minus_794"], d["intervals"], strict=True
    ):
        print(k, round(v, 6), np.round(ci, 6))
