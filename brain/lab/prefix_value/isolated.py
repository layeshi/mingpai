"""Apply promising groups in isolation starting from the unchanged 762 policy."""

import json
import subprocess
from time import monotonic

from samples import COLS, GROUPS, ROOT, check, collect, digest, np, save

BIN = ROOT / "prefix-value-bin/isolated"
FILE = BIN.with_suffix(".txt")
SOURCE = ROOT / "prefix-value-check/summary.json"
FOLDER = ROOT / "prefix-isolated"
PROBE = 159000000


def choose(doc):
    keep = {}
    for model, name in [(14, "B14"), (794, "794")]:
        results = doc["results"][name]["groups"]
        for goal in ["attack", "defense"]:
            ids = [k for k in GROUPS if results[k][goal]]
            if ids:

                def rank(k, results=results):
                    r = results[k]
                    return r["per_wall"][0] / max(1e-9, r["se"][0])

                best = max(ids, key=rank)
                keep.setdefault((model, GROUPS.index(best)), []).append(goal)
    return keep


def read(path, first, n, keys):
    a = np.fromfile(path, np.int32).reshape(n, len(keys), 20)
    assert (a[:, :, 0] == np.arange(first, first + n)[:, None]).all()
    assert (a[:, :, 1:3] == np.asarray(keys)[None]).all()
    assert (a[:, :, 3] >= 0).all() and (a[:, 0, 3] == 0).all()
    z = a[:, :, 4:]
    assert np.array_equal(
        z[:, :, 0], z[:, :, 13] + z[:, :, 15] - z[:, :, 5] - z[:, :, 14]
    )
    assert np.array_equal(z[:, :, 3], z[:, :, 6] + z[:, :, 7]) and np.array_equal(
        z[:, :, 4], z[:, :, 9] + z[:, :, 10]
    )
    assert (np.any(z != z[:, :1], axis=2) <= (a[:, :, 3] > 0)).all()
    return a


def summary(a, keys, keep):
    records = []
    for i, key in enumerate(keys):
        d = a[:, i, 4:] - a[:, 0, 4:]
        v = d.mean(0)
        n = int((a[:, i, 3] > 0).sum())
        goals = keep.get(key, [])
        attack = "attack" in goals and v[6] > 0
        defense = "defense" in goals and v[9] < 0 and v[10] <= 0
        eligible = (
            n >= 150
            and v[0] > 0
            and v[2] >= -0.001
            and v[4] <= 0.0005
            and (attack or defense)
        )
        records.append(
            {
                "reference": key[0],
                "group": GROUPS[key[1]] if i else "762",
                "goals": goals,
                "changed": n,
                "decisions": int(a[:, i, 3].sum()),
                "totals": a[:, i, 4:].sum(0).tolist(),
                "diff": d.sum(0).tolist(),
                "per_wall": v.tolist(),
                "se": (d.std(0, ddof=1) / np.sqrt(len(a))).tolist(),
                "advance": bool(eligible),
            }
        )
    return {
        "columns": COLS,
        "arms": records,
        "advance": [i for i, r in enumerate(records) if r["advance"]],
    }


if __name__ == "__main__":
    start = monotonic()
    check(ROOT, start)
    keep = choose(json.loads(SOURCE.read_text()))
    print("selected", keep)
    if not keep:
        raise SystemExit(0)
    keys = [(0, -1), *keep]
    body = "".join(f"{a} {b}\n" for a, b in keep)
    if FILE.exists():
        assert FILE.read_text() == body
    else:
        FILE.write_text(body)
    info = {
        "first": 159001000,
        "count": 16384,
        "workers": 8,
        "seconds": 3600,
        "batch": 64,
        "binary": digest(BIN),
        "settings": digest(FILE),
        "source": digest(SOURCE),
        "keys": [list(k) for k in keys],
    }

    def verify(p, k, n):
        return read(p, k, n, keys)

    probes = []
    for j in range(2):
        p = BIN.parent / f"isolated-{j}.raw"
        subprocess.run(
            [BIN, str(PROBE), "128", p], check=True, timeout=check(ROOT, start)
        )
        verify(p, PROBE, 128)
        probes.append(digest(p))
    assert probes[0] == probes[1]
    print("verified", probes[0])
    collect(FOLDER, BIN, info, verify)
    hashes = json.loads((FOLDER / "samples.json").read_text())["hashes"]
    rows = []
    for k in range(info["first"], info["first"] + info["count"], 64):
        p = FOLDER / f"{k}.raw"
        assert digest(p) == hashes[p.name]
        rows.append(verify(p, k, 64))
    assert digest(FILE) == info["settings"] and digest(SOURCE) == info["source"]
    out = summary(np.concatenate(rows), keys, keep)
    check(FOLDER, start)
    out.update({"seconds": monotonic() - start, "probe": probes})
    save(FOLDER / "summary.json", out)
    for row in out["arms"]:
        print(
            row["reference"], row["group"], row["changed"], row["diff"], row["advance"]
        )
