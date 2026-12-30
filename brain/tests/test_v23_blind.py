"""No blind seeds, no real renderer. Full inference uses previously scored A footage."""
from contextlib import contextmanager
from copy import deepcopy
import csv
import gzip
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from brain.vision.tiles import v23_blind as b


@contextmanager
def development(root):
    # The only reduced cohort lives in this test. Never expose a command-line
    # size override or an exclusion bypass to the real runner.
    old = b.read(b.DEV / "selection.json")
    selected = [old[0], old[8], old[18]]
    groups = (("rounds", 3_520_000, (0,)), ("repeat", 3_620_000, (0,)), ("stress", 3_720_000, (5,)))
    remaining = b.exclusions() - {r["wall"] for r in selected}
    original = b.version
    def version(*args):
        return "mock Blender (no renderer)" if args[0] == "blender" else original(*args)

    with patch.object(b, "version", side_effect=version):
        tools = b.tool_versions()
    with (patch.object(b, "GROUPS", groups),
          patch.object(b, "exclusions", side_effect=remaining.copy),
          patch.object(b, "tool_versions", return_value=tools)):
        rows = []
        root.mkdir()
        b.save(root / "registration.json", b.environment())
        for r in selected:
            src = b.DEV / r["group"] / r["clip"]
            job = root / r["group"] / r["clip"]
            job.mkdir(parents=True)
            for key in b.META:
                shutil.copyfile(src / (key + ".json"), job / (key + ".json"))
            b.stay.generate.write(job / "status.json", dict(state="queued"))
            rows.append(dict(r, **b.metadata(job)))
        b.save(root / "selection.json", rows)
        yield rows


def simulate_renderer(job):
    assert job == b.stay.generate.JOBS
    src = b.DEV / job.parent.name / job.name
    for name in ("video.mp4", "frames.jsonl"):
        shutil.copyfile(src / name, job / name)
    b.stay.generate.update(job, state="done")


@contextmanager
def hidden(path):
    other = path.with_name("." + path.name + ".missing")
    path.rename(other)
    try:
        yield
    finally:
        other.rename(path)


class Integration(unittest.TestCase):
    def test_sealed_development_rounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "run"
            out = root.parent / "report"
            with development(root) as rows:
                b.freeze(root)
                with self.assertRaises(ValueError):
                    b.freeze(root)
                self.assertFalse((root / "freeze.json").stat().st_mode & 0o222)
                with patch.object(b.studio, "render", side_effect=simulate_renderer) as render:
                    b.render(root, clips=[rows[0]["clip"]])
                    b.render(root)
                    self.assertEqual(render.call_count, len(rows))
                for method in (b.verify, lambda p: b.report(p, out)):
                    with self.assertRaises(ValueError):
                        method(root)
                self.assertFalse(out.exists())
                # Make *all* new answer paths, selection and control unavailable
                # to the prediction controller as well as its isolated worker.
                with (hidden(root / "rounds"), hidden(root / "repeat"), hidden(root / "stress"),
                      hidden(root / "control.json"), hidden(root / "selection.json")):
                    b.predict(root, watch=True, poll=0.01)
                info = b.verify(root)
                self.assertEqual(len(info["renders"]), len(rows))
                self.assertEqual(len(b.sealed(root / "predictions.json")), len(rows))
                files = root / "sealed" / "anon-01"
                first = info["rows"]["anon-01"]
                for path in (files / "arm_a.receipt.json", files / "receipt.json",
                             files / "arm_c.json.gz", files / "base.tracks.gz",
                             b.job_path(root, first) / "render-receipt.json",
                             root / "inbox/anon-01/render-receipt.json"):
                    with self.subTest(path=path), hidden(path):
                        self.assertBlocked(root, out)
                with hidden(root / "freeze.json"):
                    changed = b.read(root / ".freeze.json.missing")
                    changed["queue"]["anon-01"] += 1
                    b.save(root / "freeze.json", changed)
                    self.assertBlocked(root, out)
                    (root / "freeze.json").rename(root / "altered.json")
                with hidden(files / "arm_b.json.gz"):
                    b.publish(files / "arm_b.json.gz", (files / "arm_a.json.gz").read_bytes())
                    self.assertBlocked(root, out)
                    (files / "arm_b.json.gz").rename(root / "altered.gz")
                result = b.report(root, out)
                self.assertEqual(set(p.name for p in out.iterdir()), {
                    "selection.json", "freeze.json", "README.md", "render-receipts.json",
                    "predictions.json", "scored-summary.json", "turns.csv", "games.json.gz",
                    "scenarios.json", "files.json"})
                self.assertEqual(b.inventory(out), b.read(out / "files.json"))
                archived = {r["clip"]: r for r in b.read(b.EVIDENCE / "ablation.json")["rounds"]}
                games = b.read(out / "games.json.gz")
                self.assertEqual([g["clip"] for g in games], [r["clip"] for r in rows])
                for g in games:
                    ref = archived[g["clip"]]
                    for version, branch in zip(b.VERSIONS, ("v21", "v22", "v23_core"), strict=True):
                        old = ref["games"][ref["aliases"][branch]]
                        got = g["games"][version]
                        self.assertEqual(got["turns"], old["turns"])
                        self.assertEqual(got["receipt"], old["receipt"])
                        self.assertEqual(len(result["regular"][version]["ten"]), 10)
                    with gzip.open(root / "sealed" / g["anon"] / "base.tracks.gz") as now:
                        with gzip.open(b.DEV / "sealed" / g["clip"] / "candidate.tracks.gz") as then:
                            self.assertEqual(b.d.sha(now.read()), b.d.sha(then.read()))
                with (out / "turns.csv").open(encoding="utf-8-sig") as fp:
                    self.assertEqual(len(list(csv.DictReader(fp))), 12)
                self.assertEqual([result["regular"][n]["auto_ok"] for n in b.VERSIONS], [2, 3, 5])
                self.assertEqual([result["stress"][n]["auto_ok"] for n in b.VERSIONS], [2, 3, 3])
                self.assertFalse(b.read(out / "scenarios.json")[0]["triggered"])
                self.assertEqual(result["fixed_unstable"]["blocked"], {"v22": 30, "v23": 30})
                self.assertEqual(len(result["prefix_checks"]), 12)
                for c in result["prefix_checks"]:
                    self.assertTrue(c["passed"])
                    self.assertEqual(c["suffix"], 8)
                    self.assertEqual(c["original"], c["truncated"])
                    self.assertEqual(c["original"], c["fork"])
                self.assertTrue(result["passed"], result["failures"])
                self.assertEqual(info, b.verify(root))
                with self.assertRaises(ValueError):
                    b.report(root, root.parent / "second")

    def assertBlocked(self, root, out):
        for fn in (b.verify, lambda p: b.report(p, out)):
            with self.assertRaises((OSError, ValueError)):
                fn(root)
        self.assertFalse(out.exists())
        self.assertFalse((root / "opened.json").exists())


class Selection(unittest.TestCase):
    def setUp(self):
        self.used = b.exclusions()
        self.rows = [dict(group=g, slot=j, wall=b.sha_json(["mock", i]), clip=f"{i:016x}")
                     for i, (g, _, j) in enumerate(b.slots())]

    def test_registration(self):
        self.assertEqual(len(self.used), 326)
        self.assertEqual(b.d.sha(("\n".join(sorted(self.used))+"\n").encode()), b.EXCLUDED)
        self.assertEqual(len(self.rows), 20)
        self.assertEqual([r["slot"] for r in self.rows], [*range(8), *range(8), 0, 2, 5, 1])
        self.assertEqual([base for _, base, _ in b.GROUPS], [4120000, 4220000, 4320000])
        b.check_selection(self.rows, self.used)
        original = b.read(b.EVIDENCE / "excluded-walls.json")
        for field, value in (("sha256_lf", "0"*64), ("walls", original["walls"][:-1]),
                             ("walls", original["walls"][:-1]+original["walls"][:1])):
            with patch.object(b, "read", return_value={**original, field: value}):
                with self.assertRaises(ValueError):
                    b.exclusions()

    def test_collisions_and_missing_slots(self):
        for change in (dict(wall=next(iter(self.used))), dict(wall=self.rows[-1]["wall"]),
                       dict(clip=self.rows[-1]["clip"]), dict(slot=1), dict(parent_wall="0"*64)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                b.check_selection([{**self.rows[0], **change}, *self.rows[1:]], self.used)
        with self.assertRaises(ValueError):
            b.check_selection(self.rows[:-1], self.used)
        for name in ("selection.json", "freeze.json", "sealed"):
            with tempfile.TemporaryDirectory() as path, patch.object(b, "environment") as env:
                root = Path(path)
                (root/name).mkdir()
                with self.assertRaises(ValueError):
                    b.prepare(root)
                env.assert_not_called()

    def test_boundaries_batches_exclusions_and_ties(self):
        seen = []

        def build(cfg):
            n = cfg["seed"]
            self.assertLessEqual(20000, n)
            self.assertLess(n, 30000)
            seen.append(n)
            return dict(config=cfg, duration=1 if n in (20192, 20193, 20194, 29999) else 10)

        def sample(limit, test):
            seen.clear()
            with (patch.object(b.stay, "wall", lambda i: i),
                  patch.object(b.stay, "wall_id", lambda i: i),
                  patch.object(b.stay, "split", lambda i: "test" if i < limit else "train"),
                  patch.object(b.plan, "build_legacy", side_effect=build),
                  patch.object(b.public_rounds, "specialty", side_effect=test)):
                return b.choose("stress", 0, 2, {20000, 20001})

        got = sample(30000, lambda j, p: p)
        self.assertEqual(sorted(seen), list(range(20002, 20194)))
        self.assertEqual(got["config"]["seed"], 20192)
        self.assertEqual([got["config"][k] for k in ("motion", "camera", "visual")],
                         [20193, 20194, 20195])
        got = sample(20195, lambda j, p: p if p["config"]["seed"] == 20194 else None)
        self.assertEqual(got["config"]["seed"], 20194)
        self.assertEqual(len(seen), 193)
        with self.assertRaisesRegex(ValueError, "缺槽"):
            sample(20195, lambda j, p: None)
        self.assertEqual(len(seen), 193)
        got = sample(30000, lambda j, p: p if p["config"]["seed"] == 29999 else None)
        self.assertEqual(got["config"]["seed"], 29999)

    def test_actual_legacy_and_studio_contract(self):
        self.assertIs(b.stay.build, b.plan.build_legacy)
        self.assertIs(b.studio.render, b.stay.generate.render)
        self.assertTrue(b.plan.binary("cs-v1").is_file())
        self.assertTrue(b.plan.binary("sc-v1").is_file())
        for r in b.read(b.DEV / "selection.json"):
            job = b.DEV / r["group"] / r["clip"]
            game = b.read(job / "plan.json")
            base = {"rounds": 3520000, "repeat": 3620000, "stress": 3720000}[r["group"]]
            self.assertEqual(b.choose(r["group"], base, r["slot"], set(), existing=game), game)
            self.assertEqual(game["record"]["players"], ["B11"] * 4)
            cfg = game["config"]
            with patch.object(b.plan, "build", side_effect=lambda x, y: b.plan.options(x)):
                self.assertEqual(b.plan.build_legacy({k: v for k, v in cfg.items()
                                                     if k not in ("version", "policy")}), cfg)

    def test_mock_prepare_real_generate_window_and_create(self):
        r = b.read(b.DEV / "selection.json")[0]
        game = b.read(b.DEV / r["group"] / r["clip"] / "plan.json")
        with (tempfile.TemporaryDirectory() as name,
              patch.object(b, "GROUPS", (("rounds", 3520000, (0,)),)),
              patch.object(b, "environment", return_value={}),
              patch.object(b, "admission"), patch.object(b, "exclusions", side_effect=set),
              patch.object(b, "choose", return_value=game),
              patch.object(b.studio, "render") as renderer):
            root = Path(name).resolve()
            b.prepare(root)
            row, = b.validate(root)
            job = b.job_path(root, row)
            self.assertEqual(b.read(job / "settings.json"), b.read(b.DEV/r["group"]/r["clip"]/"settings.json"))
            self.assertEqual(b.read(job / "record.json"), game["record"])
            renderer.assert_not_called()
            with self.assertRaises(ValueError):
                b.prepare(root)


class Rejections(unittest.TestCase):
    def test_invalid_batches_rejected_before_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "run"
            with development(root) as rows, patch.object(b, "grade_one") as scoring:
                with hidden(root / "selection.json"):
                    for i, bad in enumerate((rows[:1], [rows[0], dict(rows[1], wall=rows[0]["wall"]), rows[2]])):
                        b.save(root / "selection.json", bad)
                        with self.assertRaises(ValueError):
                            b.freeze(root)
                        (root / "selection.json").rename(root / f"bad{i}")
                b.freeze(root)
                with patch.object(b.studio, "render", side_effect=RuntimeError("simulated failure")):
                    with self.assertRaises(RuntimeError):
                        b.render(root, clips=[rows[0]["clip"]])
                job = b.job_path(root, rows[0])
                self.assertEqual(len(list((job/"failures").glob("*.json"))), 1)
                self.assertFalse((job / "render-receipt.json").exists())
                for path in ("selection.json", "freeze.json", "control.json", "routing.json"):
                    with hidden(root / path):
                        b.save(root / path, {})
                        for fn in (b.verify, lambda r: b.report(r, root.parent / "report")):
                            with self.assertRaises((ValueError, OSError)):
                                fn(root)
                        (root / path).rename(root / ("mutated-" + path))
                with patch.object(b, "run_isolated") as run, self.assertRaises(ValueError):
                    b.predict(root)
                run.assert_not_called()
                b.save(root / "opened.json", {})
                with self.assertRaises(ValueError):
                    b.report(root, root.parent / "report")
                with self.assertRaises((ValueError, OSError)):
                    b.verify(root)
                scoring.assert_not_called()

    def test_wrong_clock_excess_tiles_or_missing_frame(self):
        r = b.read(b.DEV / "selection.json")[0]
        src = b.DEV / r["group"] / r["clip"]
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            for name in ("video.mp4", "plan.json", "settings.json", "events.json", "status.json"):
                shutil.copyfile(src/name, job/name)
            with (src / "frames.jsonl").open() as fp:
                first = json.loads(next(fp))
            for row in (dict(first, t_ms=200), dict(first, tiles=first["tiles"][:-1]), first):
                (job / "frames.jsonl").write_text(json.dumps(row)+"\n")
                with self.assertRaises((AssertionError, ValueError)):
                    b.commit_render(job, "anon-01", 387, "f"*64)
                self.assertFalse((job / "render-receipt.json").exists())

    def test_cross_segment_and_future_evidence(self):
        segments = [dict(segment=1, reset=False), dict(segment=2, reset=True)]
        for f in (0, 2):
            revision = dict(occurred_frame=f, segment=2, evidence_frame=1)
            with self.assertRaises(ValueError):
                b.trials.check_evidence({1: dict(revisions=[revision])}, segments)

    def test_foreign_prefix_cannot_change_past(self):
        full = [dict(frame=i, input_sha256=str(i), emitted=str(i)) for i in range(12)]
        fork = deepcopy(full[:3]) + [dict(r, input_sha256="other") for r in full[3:11]]
        self.assertTrue(b.audit.prefix_invariance_check(full, full[:3], fork))
        fork[2]["emitted"] = "changed"
        self.assertFalse(b.audit.prefix_invariance_check(full, full[:3], fork))
        self.assertIsNone(b.audit.prefix_invariance_check(full, full[:3], full))


class Reporting(unittest.TestCase):
    @staticmethod
    def row(i, correct, *, group="rounds"):
        wall = b.sha_json(i)
        row = dict(clip=f"{i:016x}", group=group, slot=i, wall=wall, rule="cs-v1",
                   viewer=i//2, games={}, prefix_checks=[])
        for name, n in zip(b.VERSIONS, correct, strict=True):
            turns = []
            for j in range(5):
                ok = j < n
                turns.append(dict(ok=ok, wrong=False, unsafe=False, status=b.audit.MATCH,
                                  blocked="" if ok else "暂停", source=j, reported=j+1, segment=1,
                                  frame=j, gaps=[], pending=[]))
            row["games"][name] = dict(clip=row["clip"], wall=wall, seed=i, rule=row["rule"],
                branch=name, cohort="blind", viewer=row["viewer"], batch=group,
                group="stress" if group=="stress" else "regular", turns=turns, wrong_extra=0,
                extras=0, changed=[], corrections=[], vision=dict(plays=5, frames=20),
                frame_audit=dict(frames=20))
            for f in range(min(correct[:b.VERSIONS.index(name)] or [n]), n):
                for field in ("source", "reported"):
                    row["prefix_checks"].append(dict(version=name, deadline=f, field=field, passed=True))
        return row

    def test_exact_line_and_best_game_tie_with_separate_stress(self):
        rows = [self.row(0, [1, 2, 4]), self.row(1, [1, 2, 4], group="repeat"),
                self.row(2, [1, 1, 3]), self.row(3, [1, 2, 2]), self.row(4, [0, 0, 0], group="stress")]
        fixed = dict(blocked={"v22": 30, "v23": 30})
        out = b.summarize(rows, fixed)
        self.assertTrue(out["passed"])
        self.assertEqual(out["regular"]["v23"]["strict_rate"], 0.65)
        self.assertFalse(out["all"]["v23"]["at_least_65"])
        self.assertEqual(out["stress"]["v23"]["turns"], 5)
        pair = out["regular"]["v23"]["paired"]["v21"]
        self.assertEqual(pair["removed_wall"], rows[0]["wall"])
        self.assertEqual((pair["net"], pair["helped"], pair["without_best"]), (9, 4, 6))
        self.assertEqual(out["regular"]["v23"]["fixed_paused"]["anchors"], 12)
        rows[3] = self.row(3, [1, 1, 1])
        rows[4] = self.row(4, [5, 5, 5], group="stress")
        out = b.summarize(rows, fixed)
        self.assertFalse(out["passed"])
        self.assertTrue(out["all"]["v23"]["at_least_65"])

    def test_one_game_or_red_line_cannot_advance(self):
        fixed = dict(blocked={"v22": 30, "v23": 30})
        rows = [self.row(0, [0, 1, 5]), self.row(1, [5, 5, 5])]
        self.assertFalse(b.summarize(rows, fixed)["passed"])
        rows[1] = self.row(1, [0, 1, 5])
        self.assertTrue(b.summarize(rows, fixed)["passed"])
        for k in ("wrong_removal_frames", "stable_error", "allowed_error"):
            stress = self.row(2, [1, 1, 1], group="stress")
            stress["games"]["v23"]["frame_audit"][k] = 1
            self.assertFalse(b.summarize([*rows, stress], fixed)["passed"])
        rows[0]["prefix_checks"][0]["passed"] = False
        self.assertFalse(b.summarize(rows, fixed)["passed"])
        rows[0]["prefix_checks"].pop(0)
        self.assertFalse(b.summarize(rows, fixed)["passed"])

    def test_all_specialties_retained_even_when_untriggered(self):
        games = b.read(b.DEV / "scored-games.json")
        triggered = []
        for r in b.read(b.DEV / "selection.json")[-4:]:
            job = b.DEV / "stress" / r["clip"]
            old = next(g for g in games if g["clip"] == r["clip"])
            data = dict(viewer=old["viewer"], turns=[dict(frame=t["frame"], **{
                n: t["candidate"] for n in b.VERSIONS}) for t in old["turns"]])
            result = b.scenario(job, r["slot"], data)
            self.assertIn("occluded_hand_frames", result)
            self.assertIn("small_meld_frames", result)
            triggered.append(result["triggered"])
        self.assertEqual(triggered, [False, True, False, True])


if __name__ == "__main__":
    unittest.main()

