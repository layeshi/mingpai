"""An auxiliary renderer can submit pixels and labels only."""

import io
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from public_import import FILES, digest, generate, install_locked, read, unpack


class NodeTransfer(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.job = self.root / "rounds" / "example"
        self.job.mkdir(parents=True)
        self.stage = self.root / "staged"
        self.stage.mkdir()
        self.spec = dict(format=[1024, 576, 5], frames=4)
        self.initial = dict(self.spec, state="queued", done=0, total=4, id="example")
        generate.write(self.job / "status.json", self.initial)
        generate.write(self.job / "settings.json", self.spec)
        generate.write(self.job / "plan.json", {"demo": True})
        generate.write(self.root / "freeze.json", {})
        self.r = dict(
            group="rounds",
            slot=7,
            clip="example",
            settings=digest(self.job / "settings.json"),
            plan=digest(self.job / "plan.json"),
        )
        for k in FILES:
            (self.stage / k).write_text("data " + k)
        ret = dict(clip="example", outputs={k: digest(self.stage / k) for k in FILES})
        generate.write(self.stage / "receipt.json", ret)
        generate.write(
            self.stage / "checked.json",
            dict(self.r, render=ret, freeze=digest(self.root / "freeze.json")),
        )

    def install(self):
        install_locked(self.root, self.r, self.stage)

    def test_complete_files_before_status_and_keep_receipts_separate(self):
        self.install()
        self.assertEqual(read(self.job / "status.json")["state"], "done")
        self.assertTrue(all((self.job / k).is_file() for k in FILES))
        self.assertFalse((self.job / "receipt.json").exists())
        self.assertTrue((self.stage / "receipt.json").exists())
        self.assertFalse((self.root / "sealed").exists())

    def test_cannot_take_over_a_started_job(self):
        for state in ("running", "done", "paused"):
            generate.update(self.job, state=state)
            with self.assertRaises(ValueError):
                self.install()
        self.assertFalse((self.job / "video.mp4").exists())
        generate.update(self.job, state="queued")
        (self.job / "frames.jsonl").write_text("occupied")
        with self.assertRaises(ValueError):
            self.install()
        self.assertEqual((self.job / "frames.jsonl").read_text(), "occupied")
        self.assertEqual(read(self.job / "status.json"), self.initial)

    def test_verify_both_sides(self):
        for f in (
            self.root / "freeze.json",
            self.job / "plan.json",
            self.stage / "frames.jsonl",
            self.stage / "video.mp4",
        ):
            before = f.read_bytes()
            f.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                self.install()
            self.assertEqual(read(self.job / "status.json"), self.initial)
            f.write_bytes(before)

    def test_reject_unexpected_member(self):
        a = self.root / "package.tar"
        with tarfile.open(a, "w") as tf:
            member = tarfile.TarInfo("../status.json")
            member.size = 2
            tf.addfile(member, io.BytesIO(b"{}"))
        with self.assertRaises(ValueError):
            unpack(a, self.stage)
        self.assertFalse((self.root / "status.json").exists())

    def test_alternate_renderer_matches_the_actual_sealed_video_and_labels(self):
        from public_report import render_receipts

        node = self.root / "node"
        node.mkdir()
        (node / "example.submit").touch()
        generate.write(self.root / "selection.json", [self.r])
        video, labels = [digest(self.stage / k) for k in FILES]
        sealed = [dict(clip="example", input=video, labels={"frames.jsonl": labels})]
        with self.assertRaises(ValueError):
            render_receipts(self.root, node, sealed)
        meta = read(self.stage / "checked.json")
        meta["validated"] = dict(frames=4, tiles=432, wall_faces=0)
        generate.write(self.stage / "checked.json", meta)
        self.stage.rename(node / "example")
        self.assertEqual(render_receipts(self.root, node, sealed), [meta])
        for change in (dict(input="other"), dict(labels={"frames.jsonl": "other"})):
            with self.assertRaises(ValueError):
                render_receipts(self.root, node, [sealed[0] | change])
