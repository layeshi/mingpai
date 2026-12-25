"""Exploratory, uncorrected changes summed per disagreement across two continuations."""

from samples import HELD, ROOT, Path, labels, load, np, save


def summary(a):
    y, _ = labels(a)
    delta = 0.5 * (y[:, 1] - y[:, 0] + y[:, 3] - y[:, 2])
    before, after = a[:, 517:519].T
    chi = (before == 0) & (after == 2)
    decline = (before == 2) & (after == 0)
    by_group = {}
    for name, mask in [
        ("both", chi | decline),
        ("accept", chi),
        ("decline", decline),
        ("pung_to_pass", (before == 3) & (after == 0)),
        ("discard", (before == 1) & (after == 1)),
    ]:
        d = delta[mask]
        by_group[name] = {
            "n": len(d),
            "means": d.mean(0).tolist(),
            "se": (d.std(0, ddof=1) / np.sqrt(len(d))).tolist(),
        }
        print(
            name,
            len(d),
            d.mean(0)[:6].round(5),
            round(d.std(0, ddof=1)[0] / np.sqrt(len(d)), 5),
        )
    return by_group


if __name__ == "__main__":
    a = load(ROOT / "switching")
    ix = np.searchsorted(a[:, 512], HELD - 154740000)
    result = {"exploratory": True, "train": summary(a[:ix]), "held": summary(a[ix:])}
    result["advance"] = all(
        result[s]["both"]["means"][0] > 0 for s in ["train", "held"]
    )
    save(Path("brain/evidence/b15/switching/categories.json"), result)
    print(result["advance"])
