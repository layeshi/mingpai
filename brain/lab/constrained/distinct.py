"""Change paired sampling while keeping the earlier four reward vectors fixed."""

import gzip
import json
from time import monotonic

from train import (
    OUT,
    ROOT,
    SOURCE,
    archive,
    check,
    collect,
    digest,
    improve,
    np,
    read_rollout,
    save,
)

BIN = ROOT / "distinct-bin"
DEST = OUT.parent / "distinct"


def sanity():
    # For any fixed first action the probability-weighted contribution
    # of each different reply must equal its original independent mass.
    cases = [
        [1.0, 0.0],
        [0.999, 0.001],
        [0.8, 0.1, 0.1],
        [0.3, 0.7],
        [0.01, 0.09, 0.2, 0.4, 0.3],
    ]
    worst = 0.0
    for case in cases:
        p = np.array(case)
        for i in range(len(p)):
            rest = p.copy()
            rest[i] = 0
            mass = rest.sum()
            if mass > 0:
                corrected = min(1.0, mass / 0.2) * rest / mass * max(mass, 0.2)
                worst = max(worst, float(np.abs(corrected - rest).max()))
    assert worst < 1.0e-14
    x, u = read_rollout(BIN / "a.raw", 156650000, 128, True)
    y, v = read_rollout(BIN / "b.raw", 156650000, 128, True)
    assert np.array_equal(u, v) and x[:, :235].tobytes() == y[:, :235].tobytes()
    assert x[:, 236:244].tobytes() == y[:, 236:244].tobytes()
    changes = [int((z[:, 230] != z[:, 235]).sum() // 2) for z in (x, y)]
    assert changes[1] > changes[0]
    return {
        "worst": worst,
        "groups": len(u),
        "actions": len(y),
        "different": changes,
        "digests": [digest(BIN / f) for f in ["a.raw", "b.raw"]],
    }


def run():
    start = monotonic()
    check(ROOT, start)
    test = sanity()
    print(test, flush=True)
    assert SOURCE.read_bytes() == gzip.decompress(
        (OUT.parent / "actor-iterations/8/csActorRL8.json.gz").read_bytes()
    )
    source = SOURCE
    DEST.mkdir()
    policy_hash = digest(source)
    save(
        DEST / "plan.json",
        {
            "source": policy_hash,
            "pilot": test,
            "first": 156700000,
            "step": 100000,
            "count": 16000,
            "held": 2000,
            "rounds": 4,
            "budget": 3600,
            "binary": digest(BIN / "play"),
            "normalization": digest(ROOT / "actor-il/normalization.json"),
            "proposal_floor": 0.20,
        },
    )
    for j in range(1, 5):
        check(ROOT, start)
        assert digest(source) == policy_hash
        folder = ROOT / f"distinct-r{j}"
        assert not folder.exists()
        first = 156700000 + (j - 1) * 100000
        name = f"csDistinct{j}"
        utility = json.loads((OUT / str(j) / "audit.json").read_text())["utility"]
        print("round", j, first, utility, round(monotonic() - start, 1), flush=True)
        collect(BIN / "play", folder, source, first, 16000, paired=True, distinct=True)
        check(folder, start)
        improve(folder, name, 121505 + j, utility=utility)
        check(folder, start)
        info = json.loads((folder / "rollout.json").read_text())
        assert info["distinct"] and info["paired"]
        doc = archive(folder, DEST / str(j), name, first, start, paired=True)
        history = json.loads((folder / "update.json").read_text())["history"]
        diff = sum(row["alternatives"] for row in info["parts"])
        positions = sum(row["decisions"] for row in info["parts"])
        doc.update(
            {
                "round": j,
                "source": policy_hash,
                "utility": utility,
                "decisions": positions,
                "different": diff,
                "elapsed": monotonic() - start,
            }
        )
        save(DEST / str(j) / "audit.json", doc)
        print(
            "verified",
            j,
            diff,
            positions,
            np.round(doc["main"][:5], 5),
            round(monotonic() - start, 1),
            flush=True,
        )
        if any(not abs(v["held"]["divergence"]) <= 0.05 for v in history):
            raise RuntimeError("held policy drift")
        source = folder / (name + ".json")
        assert json.loads(source.read_text())["source"] == policy_hash
        policy_hash = doc["model"]
    check(ROOT, start)
    save(
        DEST / "complete.json",
        {"rounds": 4, "final": policy_hash, "seconds": monotonic() - start},
    )


if __name__ == "__main__":
    run()
