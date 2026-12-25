"""Reconcile the locked 762 development milestone by seat, payout and physical wall."""

import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

from bellman.milestones import assess
from compare_parents import verify
from income import amounts, digest, gzip, np, parse, read, save
from screen_transition import arm, parent
from verify_balance import read as validate


def audit(root):
    p = root / "stage-retry-test"
    lock = read(root / "stage-retry-lock.json")
    meta = read(p / "comparison.json")
    assert lock["development_only"] and lock["index"] == 0
    assert lock["source"] == digest(root / "distinct-test/recheck.json")
    assert lock["binary"] == read(root / "distinct-test/comparison.json")["binary"]
    assert lock["items"] == [arm(0), arm()] and lock["target"] == parent()
    assert all(
        lock[k] == meta[k]
        for k in ("binary", "first", "count", "items", "rule", "workers")
    )
    assert lock["rule"] == "cs" and lock["lineup"] == ["base"] * 3
    n = lock["count"]
    assert n == 50000 and lock["first"] == 184360000
    verify(root, "stage-retry-parity", lock["binary"], [parent(), arm(0)])
    recheck = read(p / "recheck.json")
    progress = assess(recheck)
    assert progress == read(p / "milestones.json")
    interval = read(p / "intervals.json")
    assert interval["games_each"] == 4 * n and interval["unit"] == "wall"
    records = {}
    tables = {}
    for i, name in enumerate(["762", "794", "B13", "B14"]):
        folder = p if i < 2 else p / "reference"
        group = "candidate" if i < 2 else "base"
        key = str(i) if i < 2 else name
        path = folder / f"cs-{group}-{key}.tsv.gz"
        info, _ = validate(folder, "cs", group, key, lock["first"], n)
        prior = recheck["arms"][i] if i < 2 else recheck["references"][name]
        assert info["totals"] == prior["totals"] and info["peak_us"] < 500000
        raw = np.array(parse(gzip.decompress(path.read_bytes()), lock["first"], n))
        income, _ = amounts(raw)
        if i < 2:
            assert info["sha256"] == meta["tables"][path.name]
            assert np.array_equal(interval["means"][i][:5], raw[:, 2:7].mean(0))
        else:
            assert np.array_equal(interval[name][:5], raw[:, 2:7].mean(0))
        assert np.array_equal(
            raw[:, 0], np.repeat(np.arange(lock["first"], lock["first"] + n), 4)
        )
        assert np.array_equal(raw[:, 1], np.tile(np.arange(4), n))
        table = raw[:, 2:7].reshape(n, 4, 5)
        records[name] = {
            "stats": info,
            "by_seat": table.mean(0).tolist(),
            "payments": {k: float(v.mean()) for k, v in income.items()},
        }
        tables[name] = table
    per_seat = tables["762"].mean(0)
    b14 = tables["B14"].mean(0)
    b13 = tables["B13"].mean(0)
    gain = per_seat[:, 0] / b14[:, 0] - 1
    defense = per_seat[:, 2:4] - b13[:, 2:4]
    difference = tables["762"] - tables["B14"]
    report = {
        "lock": digest(root / "stage-retry-lock.json"),
        "development_only": True,
        "order": ["net", "win", "deal", "cost", "high"],
        "walls": n,
        "records": records,
        "milestone": progress["arms"][0],
        "checks": recheck["arms"][0]["checks"],
        "seat_gain_vs14": gain.tolist(),
        "seat_defense_vs13": defense.tolist(),
        "net_delta_se_by_seat": (
            difference[:, :, 0].std(0, ddof=1) / np.sqrt(n)
        ).tolist(),
        "net_delta_se": float(difference[:, :, 0].mean(1).std(ddof=1) / np.sqrt(n)),
    }
    save(p / "seat-audit.json", report)
    print(report["milestone"], report["checks"])
    print("seat net, win, deal, cost, high, rel14, deal13, cost13")
    print(np.round(np.column_stack([per_seat, gain, defense]), 6))
    print("762", np.round(interval["means"][0][:8], 6))
    print("limits", np.round(interval["intervals"][0][:8], 6))


if __name__ == "__main__":
    audit(Path("brain/evidence/b15"))
