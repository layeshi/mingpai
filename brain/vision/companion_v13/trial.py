"""Immutable per-run model snapshot, anonymous prediction and all-or-nothing blind scoring."""

import argparse
import fcntl
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from .studio import HOME, ROOT, META, check, read, runtime, seal, sha, slots
from . import scoring

REGISTRATION = "bae4b4f846bd946b453a397d50ce689082cb4acfd30532b63c3ae34b659d7e66"
SELECTION = "97f93351d44140a170f545bd9efc1a2c42fb973044d8404a29e1c5e14e315d17"


def roster(blind):
    check(sha(HOME/"registration.json") == REGISTRATION and sha(HOME/"selection.json") == SELECTION,
          "registration or selection changed")
    reg, rows = read(HOME/"registration.json"), read(HOME/"selection.json")
    check(reg["runtime"] == runtime(), "judge or studio version changed")
    check([(r["group"], r["name"]) for r in rows] == [(g, n) for g, n, *_ in slots()], "roster changed")
    walls = {r["wall"] for r in rows}
    check(len(walls) == len(rows) == len({r["clip"] for r in rows}) and
          not walls.intersection(reg["excluded"]), "duplicate wall/clip or historical overlap")
    test = [r for r in rows if r["group"] == "blind"]
    check(len(test) == 10 and all(r["turns"] >= 10 for r in test)
          and sum(r["turns"] for r in test) >= 100, "insufficient long games")
    return [r for r in rows if (r["group"] == "blind") == blind]


def dependencies(backend):
    from brain.vision.companion_viewer import source

    files = set(source.inputs())
    for folder in ("vision/companion", "vision/companion_viewer", "vision/tiles", "virtual"):
        files.update((ROOT/"brain"/folder).glob("*.py"))
    files.update([Path(__file__).with_name("infer.py"), ROOT/"brain/arena/live_table.py",
                  ROOT/"brain/lab/external/exam.py"])
    if backend != "opencv":
        library = HOME/"bench-env"/"onnxruntime"
        check((library/"__init__.py").is_file(), "install the isolated ONNX Runtime wheel first")
        files.add(Path(__file__).with_name("benchmark.py"))
        files.add(library/"__init__.py")
        files.update(p for p in (library/"capi").iterdir() if p.is_file())
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}


def verify_batch(folder, rows, stamp):
    """Check every sibling prediction, even when analysing only one game."""
    batch = folder / "sealed.json"
    check(batch.is_file(), "predictions have not been sealed as a batch")
    markers = read(batch)
    check(len(markers) == len(rows), "incomplete prediction batch")
    for i, (row, marker) in enumerate(zip(rows, markers, strict=True)):
        path = folder/f"prediction-{i:02}.json.gz"
        check(marker == read(folder/f"seal-{i:02}.json")
              == dict(clip=row["clip"], freeze=stamp, prediction=sha(path)),
              "sealed batch member changed")
    return sha(batch)


def candidate_proof(backend):
    folder = HOME/"runs"/"candidate"
    check((folder/"report.json").is_file(), "complete the development candidate first")
    stamp = snapshot(folder, False, backend)
    frozen, report = read(folder/"freeze.json"), read(folder/"report.json")
    rows = roster(False)
    batch = verify_batch(folder, rows, stamp)
    check(report["freeze"] == stamp and report["sealed"] == batch
          and [g["clip"] for g in report["games"]] == [r["clip"] for r in rows]
          and report["summary"] == scoring.summarize(report["games"]), "invalid candidate report")
    check(frozen["controller"] == sha(Path(__file__)) and frozen["scorer"] == sha(Path(scoring.__file__)),
          "candidate evaluation protocol changed")
    return stamp, frozen["files"]


def snapshot(folder, blind, backend="opencv"):
    frozen = folder/"freeze.json"
    if blind:
        proof, accepted = candidate_proof(backend)
    if not frozen.exists():
        files = dependencies(backend)
        if blind:
            check(files == accepted, "candidate inputs changed before blind run")
        for key, digest in files.items():
            dest = folder/"code"/key
            dest.parent.mkdir(exist_ok=True, parents=True)
            if not dest.exists():
                if sys.platform == "darwin" and (ROOT/key).stat().st_size >= 1024**2:
                    # Independent copy-on-write snapshots of the same large weights.
                    subprocess.run(["/bin/cp", "-c", ROOT/key, dest], check=True)
                else:
                    shutil.copyfile(ROOT/key, dest)
                dest.chmod(0o500 if os.access(ROOT/key, os.X_OK) else 0o400)
            check(sha(dest) == digest, "copy mismatch")
        seal(frozen, dict(blind=blind, selection=SELECTION, files=files, backend=backend,
                          scorer=sha(Path(scoring.__file__)), controller=sha(Path(__file__)),
                          candidate=proof if blind else None))
    stamp = read(frozen)
    check(stamp.get("backend", "opencv") == backend, "execution provider changed")
    check(stamp["blind"] == blind and stamp["selection"] == SELECTION, "different batch")
    if blind:
        check(stamp["candidate"] == proof and stamp["files"] == accepted, "blind candidate mismatch")
        check(stamp["scorer"] == sha(Path(scoring.__file__)) and stamp["controller"] == sha(Path(__file__)),
              "blind protocol changed")
    check({str(p.relative_to(folder/"code")): sha(p) for p in (folder/"code").rglob("*")
           if p.is_file()} == stamp["files"], "snapshot changed")
    return sha(frozen)


def receipt(row):
    job = HOME/row["group"]/row["clip"]
    stamp = read(job/"render-receipt.json")
    check(read(HOME/"selection"/(row["name"]+".json")) == row and stamp["clip"] == row["clip"]
          and stamp["selection"] == sha(HOME/"selection"/(row["name"]+".json"))
          and stamp["frames"] == row["frames"] and stamp["tiles"] == row["frames"]*108
          and sha(job/"video.mp4") == stamp["outputs"]["video.mp4"], "invalid video")
    return job, stamp


def infer(code, video, dest, backend="opencv"):
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp)
        os.link(video, work/"input.mp4")
        script = ("import runpy,sys;sys.path.insert(0,sys.argv[1]);"
                  "runpy.run_module('brain.vision.companion_v13.infer',run_name='__main__')")
        subprocess.run([sys.executable, "-B", "-I", "-c", script, str(code), backend], check=True, cwd=work,
                       env=dict(PATH=os.environ["PATH"], VECLIB_MAXIMUM_THREADS="1"))
        result = work/"out.json.gz"
        result.chmod(0o400)
        os.link(result, dest)


def predict(folder, row, stamp, index):
    job, checked = receipt(row)
    path = folder/f"prediction-{index:02}.json.gz"
    marker = folder/f"seal-{index:02}.json"
    if not marker.exists():
        backend = read(folder/"freeze.json").get("backend", "opencv")
        if not path.exists():
            infer(folder/"code", job/"video.mp4", path, backend)
        with gzip.open(path) as raw:
            data = json.load(raw)
        check(data.get("backend", "opencv") == backend and data["video_sha256"] == checked["outputs"]["video.mp4"]
              and all(len(data[k]) == row["frames"] for k in ("presented", "rows", "live_turns")),
              "invalid worker output")
        seal(marker, dict(clip=row["clip"], freeze=stamp, prediction=sha(path)))
    result = dict(clip=row["clip"], freeze=stamp, prediction=sha(path))
    check(result == read(marker), "sealed prediction changed")
    return result


def grade(folder, row, index):
    # This is the first place in the evaluation that opens the answer files.
    if row["group"] == "blind":
        rows = roster(True)
        check(0 <= index < len(rows) and rows[index] == row, "blind roster mismatch")
        check((folder/"sealed.json").is_file(), "blind batch not sealed")
        backend = read(folder/"freeze.json")["backend"]
        verify_batch(folder, rows, snapshot(folder, True, backend))
    job, checked = receipt(row)
    check({n:sha(job/n) for n in META} == row["meta"] and
          sha(job/"frames.jsonl") == checked["outputs"]["frames.jsonl"], "answers changed")
    with gzip.open(folder/f"prediction-{index:02}.json.gz") as raw:
        data = json.load(raw)
    check(data["video_sha256"] == checked["outputs"]["video.mp4"], "wrong video")
    result = scoring.audit(job, data)
    check(len(result["turns"]) == row["turns"], "turn denominator changed")
    return result


def run(folder, blind, wait, backend="opencv"):
    rows = roster(blind)
    stamp = snapshot(folder, blind, backend)
    sealed = []
    for i, row in enumerate(rows):
        job = HOME/row["group"]/row["clip"]
        while not (job/"render-receipt.json").exists():
            state = read(job/"status.json")
            check(wait and state["state"] not in ("failed", "paused"), f'not ready: {row["name"]}')
            time.sleep(15)
        previous = {"coreml-control": folder.parent/"baseline", "grip-test": HOME/"browser-long",
                    "recovery-test": HOME/"browser-grip", "finder-test": folder.parent/"recovery-test",
                    "kong-check": folder.parent/"finder-test"}.get(folder.name)
        if previous:
            # Each experiment starts after the preceding measurement on this clip.
            reference = previous/(row["name"]+".json")
            while not reference.exists():
                check(wait, "previous stage not ready")
                time.sleep(10)
        check(snapshot(folder, blind, backend) == stamp, "frozen runtime changed")
        sealed.append(predict(folder, row, stamp, i))
        print("sealed", row["name"], flush=True)
        if not blind:
            review = folder/(row["name"]+".json")
            if not review.exists():
                seal(review, grade(folder, row, i))
            if folder.name == "grip-test":
                from .browser_sweep import development_clips, measure, source
                source.CLIPS.update(development_clips())
                target = HOME/"browser-grip"
                target.mkdir(exist_ok=True)
                measure(row["name"], target, backend)
    check(sealed == [predict(folder, r, stamp, i) for i, r in enumerate(rows)], "batch changed")
    batch = folder/"sealed.json"
    if not batch.exists():
        seal(batch, sealed)
    check(read(batch) == sealed and snapshot(folder, blind, backend) == stamp, "invalid batch")
    report = folder/"report.json"
    if not report.exists():
        games = [grade(folder, row, i) for i, row in enumerate(rows)]
        seal(report, dict(freeze=stamp, sealed=sha(batch), summary=scoring.summarize(games), games=games))
    check(read(report)["sealed"] == sha(batch), "report mismatch")
    print(read(report)["summary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("baseline", "coreml-control", "grip-test", "recovery-test", "finder-test", "kong-check",
                                          "candidate", "blind"))
    parser.add_argument("--backend", choices=("opencv", "ort", "coreml", "coreml-static", "coreml-grip",
                                              "coreml-recovery", "coreml-fixed", "coreml-kongs"), default="opencv")
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    if args.stage == "coreml-control" and args.backend != "coreml":
        parser.error("use --backend coreml for coreml-control")
    if args.stage == "grip-test" and args.backend != "coreml-grip":
        parser.error("use --backend coreml-grip for grip-test")
    if args.stage == "recovery-test" and args.backend != "coreml-recovery":
        parser.error("use --backend coreml-recovery for recovery-test")
    if args.stage == "finder-test" and args.backend != "coreml-fixed":
        parser.error("use --backend coreml-fixed for finder-test")
    if args.stage == "kong-check" and args.backend != "coreml-kongs":
        parser.error("use --backend coreml-kongs for kong-check")
    folder = HOME/"runs"/args.stage
    folder.mkdir(exist_ok=True, parents=True)
    with (folder/"controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(folder, args.stage == "blind", args.wait, args.backend)
