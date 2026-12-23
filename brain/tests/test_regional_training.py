"""Replay recorded training updates and check frozen scores without a new search."""

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lab"))
from external.exam import outcome, play
from train_regional import COLUMNS, DEV, FIELDS, WALLS, Experiment, parse, train

SCORER = Path(sys.argv.pop(1))
ARENA = Path(sys.argv.pop(1)) if len(sys.argv) > 1 else None
ARCHIVE = ROOT / "evidence/b12"
TRAINING = ARCHIVE / "training"
VALIDATION = ARCHIVE / "validation"


def read(path):
    return json.loads(path.read_text())


def recorded(pool, rule, first, count, candidates):
    name = "dev" if count == DEV else (first % 1000000) // WALLS
    log = read(TRAINING / f"{rule}-{name}.json")
    assert first == log["first"]
    assert candidates == [(c["mode"], c["weights"]) for c in log["candidates"]]
    return log["candidates"]


class RegionalTraining(unittest.TestCase):
    def test_updates(self):
        freeze = read(VALIDATION / "freeze.json")
        self.assertEqual(freeze["features"], FIELDS)
        self.assertEqual(freeze["columns"], COLUMNS)
        self.assertEqual(freeze["weights"], read(TRAINING / "weights.json"))
        with tempfile.TemporaryDirectory() as folder:
            run = Experiment(SCORER, Path(folder) / "replay")
            run.compare = recorded
            train(run, None)
            self.assertEqual(read(run.out / "weights.json"), freeze["weights"])
            (run.out / "stop").touch()
            with self.assertRaisesRegex(RuntimeError, "stopped"):
                run.batch(("cs", 1, 1, "B11", "base", []))

    def test_pairs(self):
        rows = gzip.decompress(
            (VALIDATION / "cs-base-train.tsv.gz").read_bytes()
        ).splitlines()[:4]
        parse(b"\n".join(rows), 51000000, 1)
        late = rows[3].split()
        late[-2] = b"500000"
        for invalid in (rows[:3], rows[:3] + [rows[0]], rows[:3] + [b" ".join(late)]):
            with self.assertRaises(ValueError):
                parse(b"\n".join(invalid), 51000000, 1)

    def test_replay(self):
        freeze = read(VALIDATION / "freeze.json")
        with tempfile.TemporaryDirectory() as folder:
            run = Experiment(SCORER, Path(folder) / "replay")
            for rule, lineup, first, _ in freeze["groups"]:
                for mode in ("B11", "train"):
                    weights = [] if mode == "B11" else freeze["weights"][rule]
                    rows = run.batch((rule, first, 4, mode, lineup, weights))
                    path = VALIDATION / f"{rule}-{lineup}-{mode}.tsv.gz"
                    with gzip.open(path) as stream:
                        expected = parse(
                            b"".join(stream.readline() for _ in rows), first, 4
                        )
                    self.assertEqual([r[:-2] for r in rows], [r[:-2] for r in expected])

    @unittest.skipUnless(
        ARENA, "additional arena cross-check requires NumPy and region_exam"
    )
    def test_export(self):
        # Recreate the C++ shuffle with the MT19937 integer seed convention.
        import numpy as np

        for rule in ("cs", "sc"):
            with gzip.open(VALIDATION / f"{rule}-base-train.tsv.gz") as stream:
                for _ in range(64):
                    seed, seat, net, win, loss, cost, *_ = map(
                        int, stream.readline().split()
                    )
                    rng = np.random.RandomState(seed)
                    tiles = [i // 4 for i in range(108)]
                    for n in range(108, 1, -1):
                        limit = (2**32 - 1) // n * n
                        x = rng.randint(2**32)
                        while x >= limit:
                            x = rng.randint(2**32)
                        j = x % n
                        tiles[n - 1], tiles[j] = tiles[j], tiles[n - 1]
                    game = play(ARENA, rule, tiles[::-1], "B12", seat)
                    result = outcome(game, seat)
                    self.assertEqual(
                        [result[k] for k in ("net", "win", "loss", "cost")],
                        [net, win, loss, cost],
                    )


if __name__ == "__main__":
    unittest.main()
