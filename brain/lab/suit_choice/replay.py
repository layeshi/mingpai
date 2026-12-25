"""Audit the current policy against recorded first-action treatment labels."""

import json
from time import monotonic

from fit import MARGIN, ROOT, SPEC, check, load, np, parts, save
from samples import digest, generate, read


def compare(a, r, weights, count):
    assert np.array_equal(r[:, :291], a[:, :291])
    ends = a[:, 297:].reshape(-1, 3, 29)[:, :, [0, 1, 2, 3, 4, 5, 6, 7, 24]]
    z = r[:, 300:].reshape(-1, 12, 9)
    assert np.array_equal(z[:, :3], ends)
    value = np.einsum("ijk,lk->lij", weights, np.c_[a[:, :288], np.ones(len(a))])
    q = value @ SPEC.T > MARGIN
    prior = np.column_stack([q[:, 0], q[:, 1], q.all(1)])
    decision = r[:, 291:300].astype(bool)
    assert np.array_equal(decision, prior)
    full = z[:, 3:] - z[:, :1]
    changed = decision[:, :, None]
    once = changed * (z[:, 1:2] - z[:, :1])
    repeat = changed * (z[:, 2:3] - z[:, :1])
    result = {
        "exact_records": len(a),
        "checked_decisions": int(prior.size),
        "walls": count,
        "columns": [
            "plain",
            "win",
            "high",
            "deal",
            "cost",
            "self",
            "big_self",
            "paid_self",
            "net",
        ],
    }
    for name, v in [
        ("once", once),
        ("repeat", repeat),
        ("actual", full),
        ("changed_later", full - once),
    ]:
        sums = v.sum(0, dtype="d")
        se = np.sqrt(
            np.maximum(
                0,
                ((v.astype("d") ** 2).sum(0) - sums * sums / count)
                / (count - 1)
                / count,
            )
        )
        result[name] = {
            "per_trigger": (sums / len(v)).tolist(),
            "per_wall": (sums / count).tolist(),
            "se": se.tolist(),
        }
    return result


if __name__ == "__main__":
    start = monotonic()
    folder = ROOT / "suit-replay"
    check(folder, start)
    b = ROOT / "suit-choice-bin"
    src = ROOT / "suit-choice"
    m = json.loads((src / "model.json").read_text())
    w = np.asarray([z["weights"] for z in m["models"]])
    first = 154614688
    a = read(src / f"{first}.raw", first, 128)
    pilot = np.fromfile(b / "compare.raw", "f").reshape(-1, 408)
    print("exact", compare(a, pilot, w, 128)["exact_records"])
    files = generate(b / "replay", [], first, 16384, 128, folder, start, workers=8)
    assert digest(files[0]) == digest(b / "compare.raw")
    _, a = parts(load(src))
    data = np.concatenate([np.fromfile(f, "f").reshape(-1, 408) for f in files])
    result = compare(a, data, w, 16384)
    result["source"] = digest(src / "model.json")
    result["seconds"] = monotonic() - start
    check(folder, start)
    save(folder / "summary.json", result)
    print("replayed", len(a), result["seconds"])
