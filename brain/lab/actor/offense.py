"""Value different sources of Changsha gains using observed settlement amounts."""

from income import Path, amounts, digest, gzip, np, parse, read, save
from targets_794 import sensitivity


def category(raw):
    # A seat can score an opening payment independently of the win.
    net = raw[:, 2] - raw[:, 9] - raw[:, 10]
    return np.select(
        [net == 1, net == 3, net == 6, net == 18, raw[:, 4] > 0, net < 0],
        [1, 2, 3, 4, 5, 6],
        default=0,
    )


def compute(root):
    ref = read(root / "parents-paired-13.json")
    tables = []
    for part in ref["parts"]:
        base = root / part["folder"]
        paths = [base / f"cs-candidate-{k}.tsv.gz" for k in part["indices"]]
        paths.extend(base / "reference" / f"cs-base-B{k}.tsv.gz" for k in (13, 14))
        assert [digest(p) for p in paths] == part["hashes"]
        a = np.stack(
            [
                np.asarray(
                    parse(gzip.decompress(p.read_bytes()), part["first"], part["count"])
                )
                for p in paths
            ]
        )
        assert np.all(a[:, :, :2] == a[:1, :, :2])
        tables.append(a)
    data = np.concatenate(tables, axis=1)
    assert data.shape[1] == ref["games_each"]
    money, rates = map(list, zip(*(amounts(a) for a in data)))
    kinds = ["small_ron", "small_self", "big_ron", "big_self"]
    points = {k: np.array([p[k].mean() for p in money]) for k in money[0]}
    # Integer game payments must reconcile exactly before division by 393,216.
    sums = np.array([sum(p.sum() * 4 for p in model.values()) for model in money])
    assert np.array_equal(sums, data[:, :, 2].sum(1))
    assert np.array_equal(sums / data.shape[1], np.array(ref["means"])[:, 0])
    compare = {}
    for j, name in enumerate(ref["order"][:2]):
        doc = {
            "rates": {
                k: {"means": [rates[i][k].mean() for i in [j, 2, 3]]}
                for k in ["net"] + kinds
            },
            "score": {k: {"means": points[k][[j, 2, 3]].tolist()} for k in kinds},
        }
        value = sensitivity(doc)
        a, b = category(data[j]), category(data[3])
        tab = np.zeros((7, 7), dtype=int)
        np.add.at(tab, (a, b), 1)
        assert tab.sum() == len(a) and tab[3].sum() == int(
            rates[j]["big_ron"].sum() * 4
        )
        base = value["net"]
        missing = int(tab[:, 3].sum() - tab[3].sum())
        payout = value["income_per_win"]
        gain = missing / len(a) * (payout["big_ron"] - payout["small_ron"])
        compare[name] = {
            "sensitivity": value,
            "by_result_vs_B14": tab.tolist(),
            "fewer_big_ron": missing,
            "net_converting_small_ron_to_match_rate": base + gain,
            "remaining_gap_after_conversion": value["gap"] - gain,
            "net_matching_big_ron_income_only": base
            + points["big_ron"][3]
            - points["big_ron"][j],
            "delta_vs_B14": {k: float(v[j] - v[3]) for k, v in points.items()},
        }
        print(
            name,
            missing,
            base + gain,
            value["gap"] - gain,
            value["required_rate_fixed_share"],
            value["examples"][2],
        )
        print("overlap", tab[3, 3], tab[:, 3].sum(), tab[3].sum())
    out = {
        "development_only": True,
        "source": digest(root / "parents-paired-13.json"),
        "order": ref["order"],
        "games_each": ref["games_each"],
        "categories": ["neutral", *kinds, "deal", "paid_self"],
        "score": {k: v.tolist() for k, v in points.items()},
        "comparisons": compare,
    }
    save(root / "parents-offense-13.json", out)


if __name__ == "__main__":
    compute(Path("brain/evidence/b15"))
