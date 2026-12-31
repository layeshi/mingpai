"""Replay recorded training updates and check frozen scores without a new search."""

import gzip
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lab"))
from external.exam import judge, outcome, own_view, play
from select_value import STYLES, select
from train_regional import COLUMNS, DEV, FIELDS, WALLS, Experiment, parse, train

SCORER = Path(sys.argv.pop(1))
ARENA = Path(sys.argv.pop(1)) if len(sys.argv) > 1 else None
ARCHIVE = ROOT / "evidence/b12"
B13 = ROOT / "evidence/b13"
B14 = ROOT / "evidence/b14"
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


def shuffled(seed):
    # Recreate the C++ shuffle with the MT19937 integer seed convention.
    import numpy as np

    rng = np.random.RandomState(seed)
    tiles = [i // 4 for i in range(108)]
    for n in range(108, 1, -1):
        limit = (2**32 - 1) // n * n
        x = rng.randint(2**32)
        while x >= limit:
            x = rng.randint(2**32)
        j = x % n
        tiles[n - 1], tiles[j] = tiles[j], tiles[n - 1]
    return tiles[::-1]


class RegionalTraining(unittest.TestCase):
    def test_cs_v2_earth_win_for_retained_player(self):
        # Seat 2 wins an ordinary shape off the dealer's first discard.
        # The earth win is worth 7 before the two bird multipliers.
        weights = (ROOT / "evidence/b15/retained/cs-762.txt").read_bytes()
        raw = subprocess.check_output(
            [SCORER, "cs-v2", "161029658", "1", "balance", "base"], input=weights
        )
        seat = parse(raw, 161029658, 1)[2]
        self.assertEqual(seat[2:11], [28, 1, 0, 0, 1, 0, 0, 0, 21])

    def test_cs2_profile_and_seat_parity(self):
        for rule in ("cs-v1", "sc"):
            result = subprocess.run([SCORER, rule, "9355", "1", "CS2", "base"])
            self.assertEqual(result.returncode, 2)
        if ARENA is None:
            self.skipTest("requires region_exam")
        raw = subprocess.check_output([SCORER, "cs-v2", "9355", "2", "CS2", "base"])
        for seed, seat, net, win, loss, cost, *_ in parse(raw, 9355, 2):
            game = play(ARENA, "cs-v2", shuffled(seed), "CS2", seat)
            self.assertEqual(game["version"], "cs-v2")
            result = outcome(game, seat)
            self.assertEqual([result[k] for k in ("net", "win", "loss", "cost")],
                             [net, win, loss, cost])

    @unittest.skipUnless(os.getenv("MINGJU_ANDROID_LOG"), "requires Android parity output")
    def test_cs2_android_trace(self):
        """Compare actual device choices, four scores and every transfer to the desktop judge."""
        arena = ARENA or SCORER.with_name("region_exam")
        device = Path(os.environ["MINGJU_ANDROID_LOG"])
        lines = device.read_text().splitlines()
        traces = [line.split(" ", 2) for line in lines if line.startswith("cs-v2 ")]
        self.assertEqual([int(row[1]) for row in traces], list(range(9300, 9332)))
        for _, n, trace in traces:
            with self.subTest(seed=n), judge(arena, "cs-v2", shuffled(int(n)), "CS2", 0) as advance:
                choices = []
                frame = advance()
                while "scores" not in frame:
                    actions = [player["brain"] for player in frame["players"]]
                    if frame["players"][0]["legal"] != ["PASS"]:
                        choices.append(actions[0])
                    frame = advance(actions)
                played, end = trace.split(" END|", 1)
                fields = end.split("|")
                self.assertEqual(played, ";".join(choices))
                self.assertEqual(list(map(int, fields[5].split())), frame["scores"])
                self.assertEqual(fields[6], "".join(
                    f"{kind} {src}>{dst} +{amount};"
                    for src, dst, amount, kind in frame["ledger"]
                ))

    def test_changsha_default_profile(self):
        def scores(profile):
            raw = subprocess.check_output([SCORER, profile, "9090", "5", "B14", "base"])
            return [r[:-2] for r in parse(raw, 9090, 5)]

        current = scores("cs")
        self.assertEqual(current, scores("cs-v2"))
        self.assertNotEqual(current, scores("cs-v1"))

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
                    rows = run.batch(("cs-v1" if rule == "cs" else rule, first, 4, mode, lineup, weights))
                    path = VALIDATION / f"{rule}-{lineup}-{mode}.tsv.gz"
                    with gzip.open(path) as stream:
                        expected = parse(
                            b"".join(stream.readline() for _ in rows), first, 4
                        )
                    self.assertEqual([r[:-2] for r in rows], [r[:-2] for r in expected])

    def test_selection_and_builtins(self):
        styles = read(B13 / "selection/styles.json")
        with tempfile.TemporaryDirectory() as folder:
            run = Experiment(SCORER, Path(folder) / "replay")
            for rule in styles:
                rows = read(B13 / f"selection/{rule}.json")
                self.assertEqual([r["weights"] for r in rows[1:]], STYLES[rule])
                self.assertEqual(select(rows)["weights"], styles[rule])
            for rule, lineup, first, _ in read(B13 / "validation/freeze.json")[
                "groups"
            ]:
                for mode in ["B12", "B13"]:
                    rows = run.batch(("cs-v1" if rule == "cs" else rule, first, 8, mode, lineup, []))
                    with gzip.open(
                        B13 / f"validation/{rule}-{lineup}-{mode}.tsv.gz"
                    ) as stream:
                        expected = parse(
                            b"".join(stream.readline() for _ in rows), first, 8
                        )
                    self.assertEqual([r[:-2] for r in rows], [r[:-2] for r in expected])
                    if mode == "B13":
                        selected = run.batch(
                            ("cs-v1" if rule == "cs" else rule, first, 8, "value", lineup, styles[rule])
                        )
                        self.assertEqual(
                            [r[:-2] for r in rows], [r[:-2] for r in selected]
                        )

    @unittest.skipUnless(ARENA, "requires NumPy")
    def test_b13_weights_and_thresholds(self):
        import numpy as np
        from train_value import export
        from verify_value import compare

        with tempfile.TemporaryDirectory() as folder:
            inc = Path(folder) / "value.inc"
            export(B13 / "model", inc)
            self.assertEqual(
                inc.read_bytes(), (ROOT / "src/b13_weights.inc").read_bytes()
            )
        base = np.tile([1.0, 0.3, 0.2, 0.5], (20, 1))
        for score, loss, passed in [
            (1.19, 0.1, False),
            (1.3, 0.2, False),
            (1.3, 0.1, True),
        ]:
            new = np.tile([score, 0.3, loss, 0.4], (20, 1))
            self.assertEqual(compare(base, new)["passed"], passed)

    @unittest.skipUnless(ARENA, "requires NumPy and value_samples")
    def test_training_features(self):
        import numpy as np
        from train_value import BATCH, arrays, digest

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for i, rule in enumerate(("cs", "sc")):
                model = root / "parent.bin"
                np.concatenate(list(arrays(B13 / "initial", rule))).tofile(model)
                files = [root / "hand", root / "risk"]
                for parent in (False, True):
                    plan = read(
                        B13
                        / (f"model/{rule}-plan.json" if parent else "initial/plan.json")
                    )
                    first = (
                        plan["first"] if parent else plan["generator"]["seeds"][rule]
                    )
                    index = 0 if parent else i * plan["generator"]["deals"] // BATCH
                    subprocess.run(
                        [
                            SCORER.with_name("value_samples"),
                            rule,
                            str(first),
                            str(BATCH),
                            *files,
                            *([model] if parent else []),
                            "--cs-v1",
                        ],
                        check=True,
                        timeout=60,
                    )
                    self.assertEqual(
                        [digest(f) for f in files], plan["samples"]["hashes"][index]
                    )

    @unittest.skipUnless(
        ARENA, "additional arena cross-check requires NumPy and region_exam"
    )
    def test_export(self):
        for rule in ("cs", "sc"):
            for policy, path in [
                ("B12", VALIDATION / f"{rule}-base-train.tsv.gz"),
                ("B13", B13 / f"validation/{rule}-base-B13.tsv.gz"),
            ]:
                self.cross_check(rule, policy, path)

    @unittest.skipUnless(ARENA, "requires NumPy and region_exam")
    def test_discard_in_replayed_position(self):
        # Post-validation regressions. Keep the entire B12 prefix fixed and
        # inspect just the immediate responses, not the rest of the hand.
        for rule, seed, index, unsafe, safer, payee, cost in [
            ("cs", 81000011, 96, "PLAY W8", "PLAY B4", 2, 6),
            ("sc", 82000008, 91, "PLAY B8", "PLAY B3", 1, 2),
        ]:
            tiles = shuffled(seed)
            game = play(ARENA, rule, tiles, "B12", 0)
            self.assertEqual(game["moves"][index][0], unsafe)
            self.assertEqual(game["moves"][index + 1][payee], "HU")
            self.assertIn([0, payee, cost, "HU"], game["ledger"])
            changed = tiles.copy()
            changed[96:103] = reversed(changed[96:103])
            self.assertNotEqual(tiles, changed)
            views = []
            for wall in (tiles, changed):
                with judge(ARENA, rule, wall, "B13", 0) as advance:
                    frame = advance()
                    for row in game["moves"][:index]:
                        frame = advance(row)
                    views.append(own_view(frame, 0))
                    self.assertEqual(frame["players"][0]["brain"], safer)
                    after = advance([safer, "PASS", "PASS", "PASS"])
                    self.assertTrue(
                        all("HU" not in p["legal"] for p in after["players"])
                    )
            self.assertEqual(*views)

    @unittest.skipUnless(ARENA, "NumPy and training executables required")
    def test_routes(self):
        import numpy as np
        from train_choices import export as export_rank
        from train_routes import export
        from train_regional import digest
        from verify_value import compare

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "sample"
            rank = B14 / "choices"
            export_rank(read(rank / "rank.json")["weights"], output)
            self.assertEqual(
                output.read_bytes(), (ROOT / "src/b14_rank.inc").read_bytes()
            )
            supply = B14 / "supply"
            export(supply, output)
            self.assertEqual(
                output.read_bytes(), (ROOT / "src/b14_supply.inc").read_bytes()
            )
            first = str(read(supply / "plan.json")["seed"])
            subprocess.run(
                [SCORER.with_name("opportunities"), first, "2000", output, "--cs-v1"],
                check=True,
                timeout=60,
            )
            self.assertEqual(digest(output), read(supply / "samples.json")[first])
            first = str(read(rank / "plan.json")["seed"])
            subprocess.run(
                [SCORER.with_name("choice_samples"), first, "2000", output, "--cs-v1"],
                check=True,
                timeout=90,
            )
            self.assertEqual(digest(output), read(rank / "samples.json")[first])
            for kind, tag in [
                ("routes", "weights"),
                ("forecast", "forecast"),
                ("ahead", "ahead"),
                ("refined", "refined"),
            ]:
                source = B14 / kind
                export(source, output)
                self.assertEqual(
                    output.read_bytes(), (ROOT / f"src/b14_{tag}.inc").read_bytes()
                )
                plan = read(source / "plan.json")
                if kind in ("routes", "forecast"):
                    for rule, first in plan["first"].items():
                        binary = (
                            "forecast_samples"
                            if kind == "forecast"
                            else "route_samples"
                        )
                        expected = read(source / f"{rule}-samples.json")["hashes"][
                            f"{rule}-{first}"
                        ]
                        subprocess.run(
                            [
                                SCORER.with_name(binary),
                                rule,
                                str(first),
                                "4000",
                                output, "--cs-v1",
                            ],
                            timeout=60,
                            check=True,
                        )
                        self.assertEqual(digest(output), expected)
                else:
                    first = plan["first"]
                    expected = read(source / "samples.json")[str(first)]
                    subprocess.run(
                        [
                            SCORER.with_name("route_samples"),
                            kind,
                            str(first),
                            "4000",
                            output, "--cs-v1",
                        ],
                        timeout=90,
                        check=True,
                    )
                    self.assertEqual(digest(output), expected)
        base = np.tile([1.0, 0.3, 0.2, 0.5], (20, 1))
        for ratio, passed in [(1.19, False), (1.2, False), (1.21, True)]:
            after = np.tile([ratio, 0.28, 0.23, 0.6], (20, 1))
            self.assertEqual(
                compare(base, after, seed=14, require_safer=False)["passed"], passed
            )

    @unittest.skipUnless(ARENA, "requires NumPy and region_exam")
    def test_b14_archive(self):
        for rule in ("sc", "cs"):
            directory = B14 / f"{rule}-validation"
            plan = read(directory / "freeze.json")
            for name, lineup, start, count in plan["groups"]:
                self.assertEqual(rule, name)
                self.assertGreaterEqual(start, 93000000)
                for policy in ("B13", "B14"):
                    path = directory / f"{rule}-{lineup}-{policy}.tsv.gz"
                    if lineup == "base":
                        self.cross_check(rule, policy, path)
                    raw = subprocess.check_output(
                        [SCORER, "cs-v1" if rule == "cs" else rule, str(start), "16", policy, lineup]
                    )
                    with gzip.open(path) as stream:
                        expected = parse(
                            b"".join(stream.readline() for _ in range(64)), start, 16
                        )
                    self.assertEqual(
                        [r[:-2] for r in parse(raw, start, 16)],
                        [r[:-2] for r in expected],
                    )

    @unittest.skipUnless(ARENA, "requires NumPy and region_exam")
    def test_sichuan_b15_archive(self):
        folder = ROOT / "evidence/b15/sc-validation-03"
        self.assertTrue(all(read(folder / "summary.json")["gates"].values()))
        for lineup, first, _ in read(folder / "freeze.json")["groups"]:
            path = folder / f"sc-{lineup}-balance.tsv.gz"
            if lineup == "base":
                self.cross_check("sc", "B15", path)
            raw = subprocess.check_output([SCORER, "sc", str(first), "16", "B15", lineup])
            with gzip.open(path) as stream:
                expected = parse(b"".join(stream.readline() for _ in range(64)), first, 16)
            self.assertEqual([r[:-2] for r in parse(raw, first, 16)], [r[:-2] for r in expected])
        self.assertEqual(subprocess.run([SCORER, "cs", "1", "1", "B15", "base"]).returncode, 2)

    def cross_check(self, rule, policy, path):
        with gzip.open(path) as stream:
            for _ in range(64):
                seed, seat, net, win, loss, cost, *_ = map(
                    int, stream.readline().split()
                )
                game = play(ARENA, rule, shuffled(seed), policy, seat)
                result = outcome(game, seat)
                self.assertEqual(
                    [result[k] for k in ("net", "win", "loss", "cost")],
                    [net, win, loss, cost],
                )


if __name__ == "__main__":
    unittest.main()
