"""Account for every Changsha point by settlement, including bird and opening transfers."""

from payments import Path, decompose, digest, gzip, np, parse, read, save


def amounts(a):
    counts = decompose(a)
    win = a[:, 3].astype(bool)
    deal = a[:, 4].astype(bool)
    full = a[:, 2] - a[:, 9]
    plain = full - a[:, 10]
    assert np.array_equal(full > 0, win)
    parts = {"opening": a[:, 9]}
    for label, mask in [
        ("small_ron", plain == 1),
        ("big_ron", plain == 6),
        ("small_self", plain == 3),
        ("big_self", plain == 18),
        ("deal_small", (plain == -1) & deal),
        ("deal_big", (plain == -6) & deal),
        ("paid_self_small", (plain == -1) & ~deal),
        ("paid_self_big", (plain == -6) & ~deal),
    ]:
        parts[label] = full * mask
        assert np.array_equal(counts[label], mask.reshape(-1, 4).mean(1))
    assert np.array_equal(sum(parts.values()), a[:, 2])
    return {k: v.reshape(-1, 4).mean(1) for k, v in parts.items()}, counts


def check(root, source="fixed-794-seven.json"):
    report = read(root / source)
    rows = []
    for part in report["parts"]:
        folder = root / part["name"]
        files = [
            folder / f"cs-candidate-{part['index']}.tsv.gz",
            folder / "reference/cs-base-B13.tsv.gz",
            folder / "reference/cs-base-B14.tsv.gz",
        ]
        assert [digest(p) for p in files] == part["digests"]
        rows.append(
            np.stack(
                [
                    np.array(
                        parse(
                            gzip.decompress(p.read_bytes()),
                            part["first"],
                            part["count"],
                        )
                    )
                    for p in files
                ]
            )
        )
    raw = np.concatenate(rows, axis=1)
    assert len(raw[0]) == report["games"]
    assert np.array_equal(raw[:, :, 2:7].mean(1), report["means"])
    pairs = [amounts(a) for a in raw]
    out = {
        "development_only": True,
        "order": report["order"],
        "n": report["games"],
        "source": digest(root / source),
    }
    groups = {
        "ron": ("small_ron", "big_ron"),
        "self": ("small_self", "big_self"),
        "dealt": ("deal_small", "deal_big"),
        "paid_self": ("paid_self_small", "paid_self_big"),
    }
    for label, i in [("score", 0), ("rates", 1)]:
        data = [d[i] for d in pairs]
        for q in data:
            for group, keys in groups.items():
                q[group] = sum(q[k] for k in keys)
        result = {}
        for k in data[0]:
            a, b, c = [q[k] for q in data]
            result[k] = {
                "means": [float(v.mean()) for v in (a, b, c)],
                "vs14": float((a - c).mean()),
                "paired_se": float((a - c).std(ddof=1) / np.sqrt(len(a))),
                "vs13": float((a - b).mean()),
            }
        out[label] = result
    assert np.allclose(
        sum(np.asarray(out["score"][k]["means"]) for k in [*groups, "opening"]),
        raw[:, :, 2].mean(1),
    )
    return out


if __name__ == "__main__":
    root = Path("brain/evidence/b15")
    doc = check(root)
    save(root / "fixed-794-income.json", doc)
    for k, item in doc["score"].items():
        print(
            k,
            np.round(item["means"], 6),
            round(item["vs14"], 5),
            round(item["paired_se"], 5),
            np.round(doc["rates"][k]["means"], 5) if k != "opening" else "",
        )
