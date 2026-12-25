"""Compare the same 794 policy, allowing only tested identity wrappers."""

from payments import Path, decompose, digest, gzip, np, parent, parse, read, save
from screen_transition import arm


def compare(a, b):
    d = a - b
    return {"change": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d)))}


def check(root):
    records = []
    walls = set()
    parts = []
    for tag, j in [
        ("transition", 2),
        ("release", 1),
        ("table-fresh", 1),
        ("position", 1),
    ]:
        folder = root / (tag + "-test")
        m = read(folder / "comparison.json")
        count, first = m["count"], m["first"]
        assert (
            m["rule"] == "cs"
            and count == 4096
            and 180000000 <= first < first + count <= 200000000
        )
        assert walls.isdisjoint(range(first, first + count))
        walls.update(range(first, first + count))

        def identical(suffix, a, b, tag=tag, m=m):
            p = read(root / (tag + "-" + suffix) / "same.json")
            assert (
                p["binary"] == m["binary"]
                and p["rule"] == "cs"
                and p["items"] == [a, b]
            )
            assert (
                p["identical_non_timing_columns"] == [0, 1] and p["check_games"] == 192
            )

        identical("parity", parent(), m["items"][0])
        if m["items"][j] != arm():
            identical("prior", arm(), m["items"][j])
        paths = [folder / f"cs-candidate-{i}.tsv.gz" for i in range(len(m["items"]))]
        assert all(digest(p) == m["tables"][p.name] for p in paths)
        paths.extend(folder / "reference" / f"cs-base-B{i}.tsv.gz" for i in (14, 13))
        batch = [
            np.asarray(parse(gzip.decompress(p.read_bytes()), first, count))
            for p in paths
        ]
        assert all(np.array_equal(q[:, :2], batch[0][:, :2]) for q in batch)
        # The free policy may pass on an opening SHOW. Keep every actual payment.
        assert all(np.array_equal(q[:, 9], batch[0][:, 9]) for q in batch[-2:])
        assert all(np.isin(q[:, 9] - batch[0][:, 9], [0, -3]).all() for q in batch[:-2])
        assert np.array_equal([q[:, 2:9].mean(0) for q in batch[:-2]], m["rows"])
        records.append(np.stack([batch[i] for i in (j, 0, -2, -1)]))
        scores = [decompose(q)["net"] for q in batch[:-2]]
        parts.append(
            {
                "tag": tag,
                "index": j,
                "first": first,
                "count": count,
                "hashes": [digest(p) for p in paths],
                "net_vs794": [compare(q, scores[j]) for q in scores],
            }
        )
    data = [decompose(q) for q in np.concatenate(records, axis=1)]
    stats = {}
    for k in data[0]:
        a, p, b, c = [q[k] for q in data]
        stats[k] = {
            "means": [float(x.mean()) for x in (a, p, b, c)],
            "vs762": compare(a, p),
            "vs14": compare(a, b),
        }
    return {
        "development_only": True,
        "parts": parts,
        "order": ["794", "762", "B14", "B13"],
        "games": 4 * len(walls),
        "measures": stats,
    }


if __name__ == "__main__":
    root = Path("brain/evidence/b15")
    report = check(root)
    save(root / "fixed-794.json", report)
    for k, v in report["measures"].items():
        print(k, np.round(v["means"], 6), v["vs762"])
    for p in report["parts"][-2:]:
        print(p["tag"], p["net_vs794"])
