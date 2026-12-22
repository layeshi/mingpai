"""Exercise the actual runner, saved records, pause/reload and publication gate."""

import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "arena"))
from engine import freeze, plan
from stats import estimate, report
from store import Run, audit, read, save

binary = Path(sys.argv[1]).resolve()


def faults(run, proof=None, cfg=None, jobs=None):
    attempts = {i: r.get("evidence") for i, r in run.records.items()}
    return {
        f["code"]
        for f in audit(
            cfg or run.cfg,
            jobs or run.jobs,
            run.records,
            attempts,
            proof or {"hidden": True, "splits": True, "corpus": run.cfg["corpus"]},
        )
    }


def test(folder):
    assert estimate([])["mean"] is None
    assert estimate([1, -1])["verdict"].startswith("区间包含零")
    assert estimate([1])["ci"] is None
    for rule in ["cs-v1", "mcr-v2"]:
        try:
            freeze(binary, rule=rule)
            raise AssertionError(rule)
        except ValueError:
            pass
    cfg = freeze(binary, count=1, mode=24)
    jobs = list(plan(cfg))
    assert len(jobs) == 48 and len({tuple(j["layout"]) for j in jobs}) == 24
    assert len({j["wall"] for j in jobs}) == 1
    for a, b in zip(jobs[::2], jobs[1::2]):
        assert a["seeds"] == b["seeds"] and a["layout"] == b["layout"]
        assert all(
            x == y for s, (x, y) in enumerate(zip(a["policies"], b["policies"])) if s != a["seat"]
        )
    full = Run(
        folder / "full", binary, {"count": 1, "mode": 24, "candidate": "B1", "reference": "B1"}
    )
    full.run()
    assert full.details()["mean"] == 0 and full.details()["complete"] == 1
    assert all(p["first"] is None for p in full.details()["pairs"])
    run = Run(folder / "main", binary, {"count": 2})
    run.run(stop_after=3)
    assert run.details()["partial"] == 1 and run.details()["mean"] is None
    frozen = (run.path / "0.z").read_bytes()
    reopened = Run(run.path, binary)
    reopened.run()
    assert reopened.verify()["passed"]
    assert len(reopened.records) == 16 and reopened.details()["complete"] == 2
    reopened.run()
    assert (run.path / "0.z").read_bytes() == frozen and len(reopened.records) == 16
    game = reopened.game(0)
    other = next(
        a
        for a in game["frames"][2]["players"][0]["legal"]
        if a != game["frames"][2]["players"][0]["action"]
    )
    branch = reopened.branch(0, 2, other)
    assert branch["frames"][2]["players"][0]["action"] == other
    assert reopened.game(0) == game
    swapped = Run(folder / "reverse", binary, {"count": 2, "candidate": "B1", "reference": "B2"})
    swapped.run()
    x = reopened.details()
    y = swapped.details()
    assert x["mean"] != 0 and x["mean"] == -y["mean"]
    assert all(p["delta"] == -q["delta"] for p, q in zip(x["pairs"], y["pairs"]))
    assert not faults(reopened)
    assert "hidden-information" in faults(reopened, {"hidden": False, "splits": True})
    assert "corpus" in faults(reopened, {"hidden": True, "splits": False})
    assert "sample-overlap" in faults(
        reopened, cfg=dict(reopened.cfg, training_walls=[reopened.jobs[0]["wall"]])
    )
    assert "held-out-opponent" in faults(
        reopened, cfg=dict(reopened.cfg, held_out=["X"], tuned_opponents=["X"])
    )
    assert "budget" in faults(reopened, cfg=dict(reopened.cfg, threads=4))
    bad = [dict(reopened.jobs[0], seeds=[0] * 4), *reopened.jobs[1:]]
    assert {"manifest", "random-source"} <= faults(reopened, jobs=bad)
    reopened.records[0]["job"] = "wrong"
    assert "mismatch" in faults(reopened)
    del reopened.records[0]
    assert reopened.details()["complete"] == 1 and "missing" in faults(reopened)
    (run.path / "0.z").write_bytes(b"damaged")
    assert Run(run.path, binary).details()["state"] == "invalid"
    (run.path / "0.z").write_bytes(frozen)
    altered = read(run.path / "plan.json")
    altered["cfg"]["seed"] = 27
    save(run.path / "plan.json", altered)
    try:
        reopened.run()
        raise AssertionError("changed plan")
    except ValueError:
        pass
    trial = Run(folder / "failed", binary, {"count": 1})
    with patch("store.play", side_effect=subprocess.TimeoutExpired("judge", 10)):
        trial.run(stop_after=1)
    trial.run()
    assert trial.state["state"] == "invalid" and trial.details()["failed"] == 1
    assert trial.details()["sides"][0]["timeouts"] == 1
    (trial.path / "0.json").unlink()
    loaded = Run(trial.path, binary)
    assert "lost-result" in [x["code"] for x in loaded.verify()["errors"]]
    assert loaded.details()["mean"] is None
    cfg = freeze(binary, count=1)
    jobs = list(plan(cfg))
    sample = {}
    for j, value in zip(jobs, [6, 4, -2, -3, 1, 2, -1, -2]):
        sample[j["id"]] = {
            "score": value,
            "rank": 2,
            "status": "ok",
            "actions": [],
            "scores": [0] * 4,
            "winner": -1,
            "payer": -1,
            "elapsed": 0,
        }
    example = report(cfg, jobs, sample)
    assert example["mean"] == 0.75 and example["complete"] == 1
    assert example["sides"][0]["net"] == 1 and example["sides"][1]["net"] == 0.25
    print("8 games = 1 wall, delta=0.75; 48-game self comparison=0; swapped", x["mean"], y["mean"])
    print(
        "resume, branch, missing seats, errors, timeout, contamination, hidden, random and budget checks passed"
    )


with tempfile.TemporaryDirectory() as folder:
    test(Path(folder))
