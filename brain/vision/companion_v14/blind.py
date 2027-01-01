"""Gate 2. Register whole cs-v1 games, seal both engines, then open the batch."""

import argparse
from contextlib import contextmanager
import csv
import fcntl
import io
import itertools
import json
import os
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys
import tempfile

from brain.vision.companion_v13 import studio as v13_studio
from brain.vision.companion_v13.studio import (
    ROOT, META, check, generate, plan, read, runtime, sha, wall_id,
)
from brain.vision.companion_v13 import diagnostics, postmortem, results, scoring
from brain.vision.companion_viewer import source
from . import regress

HOME = ROOT / "build/companion/v14/blind"
ENGINE = ROOT / "brain/vision/companion/long_game.py"
CONTROLLER = Path(__file__).resolve()
FORMAT = [1024, 576, 5]
VERSIONS = ("v1.4", "v1.3")
GROUPS = ("long", "kong", "all")
OUTPUTS = ("video.mp4", "frames.jsonl")


def _inside(path):
    """Only real paths below the blind root, including on resumed jobs."""
    out = path.resolve()
    check(out == path and out.is_relative_to(HOME) and HOME == ROOT / "build/companion/v14/blind",
          f"protected path outside blind output or symlink: {path}")
    return out


def _output(path):
    out = _inside(path)
    if out.exists() and not out.is_dir():
        check(out.is_file() and out.stat().st_nlink == 1, f"protected linked file: {out}")
    return out


@contextmanager
def _lock(path):
    _output(path).parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _readonly(path):
    check(_output(path).is_file() and path.stat().st_mode & 0o777 == 0o400,
          f"missing or unsealed: {path}")
    return path


def _publish(path, content):
    """Atomically publish once. A retry may only confirm the identical bytes."""
    _output(path).parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
            tmp.write(content)
            tmp.flush()
            os.fchmod(tmp.fileno(), 0o400)
            os.fsync(tmp.fileno())
            os.link(tmp.name, path)
    check(_readonly(path).read_bytes() == content, f"seal mismatch: {path}")


def _encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def seal(path, obj):
    _publish(path, _encode(obj))


def _verify(path, obj):
    check(_readonly(path).read_bytes() == _encode(obj), f"changed: {path}")


def exclusions():
    prior = read(v13_studio.HOME / "selection.json")
    walls = {row["wall"] for row in prior}
    check(len(prior) == len(walls) == 15, "incomplete v1.3 selection")
    # The shared scanner already checks 108-card video records in build and
    # outputs/virtual-table. Its one skipped tree must be this queue, not v1.3.
    previous = v13_studio.HOME
    try:
        v13_studio.HOME = HOME
        excluded = set(v13_studio.exclusions())
    finally:
        v13_studio.HOME = previous
    excluded.update(walls)
    check(len(excluded) >= 366 and walls <= excluded, "incomplete wall exclusions")
    return sorted(excluded)


def slots():
    for i in range(10):
        yield "long", f"v14-long-{i:02}", 7500000 + 10000 * i, i % 4
    yield "kong", "v14-claimed", 7200000, 1
    yield "kong", "v14-concealed", 7210000, 2
    yield "kong", "v14-upgrade", 7220000, 3


def _plays(game, viewer):
    return [e for e in game["events"] if e["seat"] == viewer and e["action"] == "PLAY"]


def match(game, name, viewer):
    plays = _plays(game, viewer)
    if name == "long" or name.startswith("v14-long-"):
        return len(plays) >= 10
    check(name in ("v14-claimed", "v14-concealed", "v14-upgrade"), "unknown slot")
    if len(plays) < 6:
        return False
    for e in game["events"]:
        if (e["seat"] != viewer or e["action"] not in ("BU", "OPEN", "UPGRADE")
                or e["end"] >= plays[-1]["time"]):
            continue
        if name == "v14-upgrade":
            if e["action"] == "UPGRADE":
                return True
        elif e["action"] in ("BU", "OPEN") and (e["source"] == viewer) == (name == "v14-concealed"):
            return True
    return False


def select(group, name, start, seat, used):
    for seed in range(start, start + 50000):
        key = wall_id(plan.wall(seed))
        if key in used or int(key[:8], 16) % 10 != 9:
            continue
        game = plan.build_legacy(dict(rule="cs", seat=seat, seed=seed, motion=seed+1,
                                      camera=seed+2, visual=seed+3, layout="natural",
                                      room="random", style="random", light="random"))
        if match(game, name, seat):
            check(game["record"]["version"] == "cs-v1" and key == wall_id(game["record"]["wall"]),
                  "rule or wall changed")
            return key, game
    raise RuntimeError(f"no qualifying seed for {group}/{name}")


def _registration():
    return dict(runtime=runtime(), excluded=exclusions(), slots=list(slots()),
                selector=sha(CONTROLLER), format=FORMAT, engine_sha=sha(ENGINE))


def _slot(name):
    return _output(HOME / "selection" / (name + ".json"))


def _job(row):
    clip = row["clip"]
    check(row["group"] in ("long", "kong") and len(clip) == 16
          and all(c in "0123456789abcdef" for c in clip), "invalid job path")
    return _output(HOME / row["group"] / clip)


def _meta(job):
    return {n: sha(_output(job / n)) for n in META}


def _verify_inputs(row, reg):
    job = _job(row)
    check(runtime() == reg["runtime"] and _meta(job) == row["meta"], "render inputs changed")
    cfg = read(job / "settings.json")
    check(cfg == dict(quality="evaluation", format=FORMAT, frames=row["frames"],
                      start=0, length=row["frames"] / FORMAT[2]), "bad render settings")
    return job


def _check_row(row, slot, used, registration):
    group, name, start, seat = slot
    key, seed = row["wall"], row["seed"]
    check((row["group"], row["name"], row["seat"]) == (group, name, seat)
          and row["registration"] == registration and row["frames"] > 0
          and row["turns"] >= (10 if group == "long" else 6)
          and start <= seed < start + 50000 and key == wall_id(plan.wall(seed))
          and int(key[:8], 16) % 10 == 9 and key not in used, f"invalid selection: {name}")
    _verify(_slot(name), row)
    used.add(key)


def _check_roster(rows, reg):
    walls = {r["wall"] for r in rows}
    check(len(rows) == len(walls) == len({r["clip"] for r in rows}) == 13
          and walls.isdisjoint(reg["excluded"]), "duplicate clip/wall or historical overlap")
    check(sum(r["turns"] for r in rows if r["group"] == "long") >= 100, "too few long turns")


@contextmanager
def _studio(jobs):
    previous = generate.JOBS, generate.FORMATS
    try:
        generate.JOBS = _output(jobs)
        generate.FORMATS = dict(generate.FORMATS, evaluation=FORMAT)
        yield
    finally:
        generate.JOBS, generate.FORMATS = previous


def prepare():
    with _lock(HOME / "prepare.lock"):
        reg = _registration()
        seal(HOME / "registration.json", reg)
        registration = sha(HOME / "registration.json")
        used, rows = set(reg["excluded"]), []
        for slot in slots():
            group, name, start, seat = slot
            path = _slot(name)
            if not path.exists():
                check(not (HOME / "selection.json").exists(), "missing sealed selection member")
                key, game = select(*slot, used)
                with _studio(HOME / group):
                    cfg = generate.window(game, "evaluation", 0, 0)
                    job = generate.create(game, cfg)
                seal(path, dict(group=group, name=name, clip=job.name, wall=key, seat=seat,
                                seed=game["config"]["seed"], registration=registration,
                                turns=len(_plays(game, seat)), frames=cfg["frames"], meta=_meta(job)))
            row = read(_readonly(path))
            _check_row(row, slot, used, registration)
            job = _verify_inputs(row, reg)
            game = read(job / "plan.json")
            check(game["config"]["seat"] == seat and game["config"]["seed"] == row["seed"]
                  and game["record"]["version"] == "cs-v1"
                  and wall_id(game["record"]["wall"]) == row["wall"] and match(game, name, seat)
                  and len(_plays(game, seat)) == row["turns"], "plan mismatch")
            rows.append(row)
            print(group, name, job.name, row["turns"], row["frames"], flush=True)
        _check_roster(rows, reg)
        seal(HOME / "selection.json", rows)


def roster():
    reg = _registration()
    _verify(HOME / "registration.json", reg)
    registration = sha(HOME / "registration.json")
    rows = read(_readonly(HOME / "selection.json"))
    _verify(HOME / "selection.json", rows)
    _check_roster(rows, reg)
    used = set(reg["excluded"])
    for row, slot in zip(rows, slots(), strict=True):
        _check_row(row, slot, used, registration)
    return reg, rows


def _receipt(row):
    job = _job(row)
    # During inference input.mp4 is a second link to this read-only input.
    return dict(clip=row["clip"], frames=row["frames"], tiles=108 * row["frames"], wall_faces=0,
                selection=sha(_readonly(_slot(row["name"]))),
                outputs={key: sha(_inside(job / key)) for key in OUTPUTS})


def receipt(row):
    stamp = _receipt(row)
    _verify(_job(row) / "render-receipt.json", stamp)
    return stamp


def render():
    with _lock(HOME / "queue.lock"), _studio(HOME):
        reg, rows = roster()
        for row in rows:
            check(shutil.disk_usage(HOME).free >= 20 * 1024**3, "less than 20 GiB free")
            job = _verify_inputs(row, reg)
            path = _output(job / "render-receipt.json")
            if path.exists():
                receipt(row)
            else:
                import audit

                check(__debug__, "studio validator requires assertions")
                # generate.work would otherwise build shared assets outside HOME.
                check((ROOT / "build/virtual/ocean/T1.png").is_file(), "missing studio textures")
                _output(HOME / "render.lock")
                for child in job.iterdir():
                    _output(child)
                if read(job / "status.json")["state"] == "paused":
                    (job / "pause").unlink(missing_ok=True)
                generate.render(job)
                check(read(job / "status.json")["state"] == "done", "render incomplete")
                _verify_inputs(row, reg)
                result = audit.validate(job)
                check(result["frames"] == row["frames"] and result["tiles"] == 108 * row["frames"]
                      and result["wall_faces"] == 0, "studio validation failed")
                seal(path, _receipt(row))
            print("validated", row["name"], job.name, row["frames"], flush=True)


def dependencies():
    files = set(source.inputs())
    for folder in ("vision/companion", "vision/companion_viewer", "vision/companion_v13",
                   "vision/companion_v14", "vision/tiles", "virtual"):
        files.update((ROOT / "brain" / folder).glob("*.py"))
    files.update((ROOT / "brain/arena/live_table.py", ROOT / "brain/lab/external/exam.py"))
    library = v13_studio.HOME / "bench-env/onnxruntime"
    check((library / "__init__.py").is_file(), "missing ONNX Runtime")
    files.update(p for p in library.rglob("*") if p.is_file())
    check(all(not p.resolve().is_relative_to(HOME) for p in files), "recursive snapshot input")
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}


def _manifest(rows):
    return dict(registration=sha(_readonly(HOME / "registration.json")),
                selection=sha(_readonly(HOME / "selection.json")),
                receipts={r["clip"]: sha(_readonly(_job(r) / "render-receipt.json")) for r in rows},
                engine_sha=sha(ENGINE), controller=sha(CONTROLLER), scorer=sha(Path(scoring.__file__)),
                versions=list(VERSIONS), backend=regress.BACKEND, files=dependencies())


def _copy(src, dest):
    _output(dest).parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        copy = Path(tmp) / src.name
        if sys.platform == "darwin" and src.stat().st_size >= 1024**2:
            subprocess.run(["/bin/cp", "-c", src, copy], check=True)
        else:
            shutil.copyfile(src, copy)
        copy.chmod(0o500 if os.access(src, os.X_OK) else 0o400)
        os.link(copy, dest)


def _verify_code(code, files):
    actual = {}
    for path in _output(code).rglob("*"):
        if _output(path).is_file():
            key = str(path.relative_to(code))
            check(key in files and path.stat().st_mode & 0o777 ==
                  (0o500 if os.access(ROOT / key, os.X_OK) else 0o400), "unexpected snapshot file")
            actual[key] = sha(path)
    check(actual == files, "frozen code or weights changed")


def snapshot(folder, rows):
    path, code = _output(folder / "freeze.json"), _output(folder / "code")
    manifest = _manifest(rows)
    if not path.exists():
        check(not any(folder.glob("prediction-*.json.gz")) and not any(folder.glob("seal-*.json"))
              and not (folder / "sealed.json").exists(), "missing freeze for existing predictions")
        for key in manifest["files"]:
            dest = _output(code / key)
            if not dest.exists():
                _copy(ROOT / key, dest)
        _verify_code(code, manifest["files"])
        seal(path, manifest)
    else:
        _verify(path, manifest)
        _verify_code(code, manifest["files"])
    return sha(path)


def _verify_snapshot(folder, rows, stamp):
    path = _readonly(folder / "freeze.json")
    check(sha(path) == stamp, "freeze changed")
    manifest = _manifest(rows)
    _verify(path, manifest)
    _verify_code(folder / "code", manifest["files"])


# Gate 1's worker selects StaticFinder + StaticFaces, watch_grip=True and
# cv2.setNumThreads(2). Only the engine varies. Import it from the frozen copy.
WORKER = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from brain.vision.companion_v14 import regress
regress._worker(Path("input.mp4"), sys.argv[2], Path("out.json.gz"))
"""


def infer(code, video, version, dest):
    with tempfile.TemporaryDirectory(dir=_output(dest).parent) as tmp:
        work = Path(tmp)
        os.link(_inside(video), work / "input.mp4")
        subprocess.run([sys.executable, "-B", "-I", "-c", WORKER, str(_output(code)), version],
                       check=True, cwd=work, env=dict(PATH=os.environ["PATH"], VECLIB_MAXIMUM_THREADS="1"))
        output = work / "out.json.gz"
        _readonly(output)
        os.link(output, dest)


def _prediction(folder, index):
    return _output(folder / f"prediction-{index:02}.json.gz")


def _load(path, row, version):
    job = _job(row)
    stamp = read(_readonly(job / "render-receipt.json"))
    clip = regress.Clip(row["group"], row["name"], job / "video.mp4", stamp["outputs"]["video.mp4"], row)
    return regress._load(_readonly(path), clip, version)


def _marker(folder, row, version, stamp, index):
    return dict(clip=row["clip"], version=version, freeze=stamp,
                prediction=sha(_readonly(_prediction(folder, index))))


def predict(folder, row, version, stamp, index):
    marker = _output(folder / f"seal-{index:02}.json")
    if not marker.exists():
        path = _prediction(folder, index)
        if not path.exists():
            infer(folder / "code", _job(row) / "video.mp4", version, path)
        _load(path, row, version)
        seal(marker, _marker(folder, row, version, stamp, index))
    expected = _marker(folder, row, version, stamp, index)
    _verify(marker, expected)
    return expected


def _lanes(rows):
    check(len(rows) == len({r["clip"] for r in rows}) == 13, "incomplete paired roster")
    return enumerate(itertools.product(rows, VERSIONS))


def _markers(folder, rows, stamp):
    markers = []
    for i, (row, version) in _lanes(rows):
        marker = _marker(folder, row, version, stamp, i)
        _verify(folder / f"seal-{i:02}.json", marker)
        markers.append(marker)
    return markers


def verify_batch(folder, rows, stamp):
    """No partial cohorts, single-engine batches or replacement predictions."""
    batch = _readonly(folder / "sealed.json")
    check(sha(_readonly(folder / "freeze.json")) == stamp, "wrong freeze")
    _verify(batch, _markers(folder, rows, stamp))
    return sha(batch)


def _ready():
    reg, rows = roster()
    for row in rows:
        _verify_inputs(row, reg)
        receipt(row)
    return rows


def _run_batch(folder, rows, stamp):
    batch = folder / "sealed.json"
    if not batch.exists():
        markers = []
        for i, (row, version) in _lanes(rows):
            _verify_snapshot(folder, rows, stamp)
            markers.append(predict(folder, row, version, stamp, i))
            print("sealed", row["name"], version, flush=True)
        check(markers == _markers(folder, rows, stamp), "prediction changed during batch")
        seal(batch, markers)
    digest = verify_batch(folder, rows, stamp)
    return grade(folder, rows, stamp, digest)


def evaluate():
    folder = _output(HOME / "runs/blind")
    with _lock(folder / "controller.lock"):
        rows = _ready()
        return _run_batch(folder, rows, snapshot(folder, rows))


def _errors(entries, quality):
    """Follow v1.3 postmortem, restarting both streaks and follow-up at each game."""
    games, lengths, errors, disagreements = [], [], [], []
    extras, plays, hidden = [], [], []
    for entry in entries:
        name, score = entry["name"], entry["score"]
        turns = score["turns"]
        runs = []
        for exact, items in itertools.groupby(enumerate(turns, 1), key=lambda it: it[1]["exact"]):
            if not exact:
                indices = [i for i, _ in items]
                runs.append([indices[0], indices[-1]])
                lengths.append(len(indices))
        for i, turn in enumerate(turns, 1):
            changes = postmortem.deviations(turn)
            if changes:
                errors.append(dict(game=name, turn=i, deadline=turn["frame"], changes=changes,
                                   hint=turn["first"]["tile"] if turn["first"] else None,
                                   best=turn["best"], next_exact=turns[i]["exact"] if i < len(turns) else None))
            if turn["first"] and not turn["first_correct"]:
                disagreements.append(dict(game=name, turn=i, first=turn["first"], best=turn["best"],
                                          quality=results.first_quality(turn)))
        for cue in score["extra_calls"]:
            overlap = [c for c in score["calls"]
                       if c["landing_frame"]-1 <= cue["frame"] <= c["window_end_frame"]]
            extras.append(dict(game=name, cue=cue, time_overlap=overlap))
        plays.extend(dict(game=name, cue=cue) for cue in score["extra_plays"])
        hidden.extend(dict(name=name, **r) for r in entry["diagnostics"]["recovery"] if not r["target_seen"])
        games.append(dict(name=name, errors=runs,
                          missed=[dict(turn=i, frame=t["frame"], look=t["look"])
                                  for i, t in enumerate(turns, 1) if not t["first"]],
                          missed_calls=[c for c in score["calls"] if c["legal_calls"] and not c["hit"]]))
    check(sum(lengths) == quality["turns"] - quality["exact"] == len(errors)
          and max(lengths, default=0) == quality["max_consecutive_errors"]
          and sum(e["next_exact"] is True for e in errors) == quality["exact_next_turn"],
          "streak mismatch")
    return dict(games=games, errors=errors, disagreements=disagreements,
                extra_calls=extras, extra_plays=plays, hidden_draws=hidden,
                total_hidden_draws_before_play=len(hidden), streak_lengths=lengths,
                mean_streak=mean(lengths) if lengths else None,
                mean_persistence_turns=sum(n*(n+1)//2 for n in lengths)/len(errors) if errors else None)


def summarize(games):
    summary, errors = {}, {}
    for group in GROUPS:
        summary[group], errors[group] = {}, {}
        for version in VERSIONS:
            entries = [g for g in games if g["version"] == version
                       and (group == "all" or g["group"] == group)]
            quality = results.quality([g["score"] for g in entries])
            detail = errors[group][version] = _errors(entries, quality)
            timing = results.timing([ms for g in entries for ms in g["times"]])
            check(timing["n"] == quality["frames"], "frame denominator changed")
            summary[group][version] = dict(
                **quality, **timing, peak_mib=round(max(g["diagnostics"]["peak_mb"] for g in entries), 2),
                redlines_ok=quality["illegal"] == quality["absent"] == quality["stale"] == 0,
                error_runs=len(detail["streak_lengths"]),
                **{k: detail[k] for k in ("streak_lengths", "mean_streak", "mean_persistence_turns",
                                          "total_hidden_draws_before_play")})
    return summary, errors


def _comparison(summary):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=["group", "version", *summary["long"]["v1.4"]])
    writer.writeheader()
    for group in GROUPS:
        for version in VERSIONS:
            fields = {k: json.dumps(v, sort_keys=True, allow_nan=False) if isinstance(v, (dict, list)) else v
                      for k, v in summary[group][version].items()}
            writer.writerow(dict(group=group, version=version, **fields))
    return out.getvalue().encode()


def grade(folder, rows, stamp, digest):
    """This is the only scoring entry point, including on a resumed run."""
    check(folder == HOME / "runs/blind" and (folder / "sealed.json").is_file(), "batch not sealed")
    check(verify_batch(folder, rows, stamp) == digest == sha(folder / "sealed.json"), "invalid batch")
    check(_ready() == rows, "roster changed before scoring")
    _verify_snapshot(folder, rows, stamp)
    markers = read(folder / "sealed.json")
    games = []
    for i, (row, version) in _lanes(rows):
        job, path = _job(row), _prediction(folder, i)
        check(sha(path) == markers[i]["prediction"], "prediction changed before scoring")
        data = _load(path, row, version)
        score = scoring.audit(job, data)
        check(score["clip"] == row["clip"] and score["frames"] == row["frames"]
              and len(score["turns"]) == row["turns"], "score denominator changed")
        info = diagnostics.analyze(job, data, score)
        games.append(dict(group=row["group"], name=row["name"], version=version, clip=row["clip"],
                          prediction=markers[i]["prediction"], score=score, diagnostics=info,
                          quality=results.quality([score]), times=[r["ms"] for r in data["rows"]]))
    summary, errors = summarize(games)
    _verify_snapshot(folder, rows, stamp)
    check(verify_batch(folder, rows, stamp) == digest, "batch changed during scoring")
    for game in games:
        game["timing"] = results.timing(game.pop("times"))
    report = dict(freeze=stamp, sealed=digest, summary=summary, games=games)
    seal(folder / "summary.json", summary)
    seal(folder / "blind-errors.json", errors)
    _publish(folder / "comparison.csv", _comparison(summary))
    seal(folder / "report.json", report)
    return summary


def status():
    """Read-only, including before the queue has been created."""
    folder = _output(HOME / "runs/blind")
    registration, selection = HOME / "registration.json", HOME / "selection.json"
    rows = read(_readonly(selection)) if selection.is_file() else []
    rendered = frames = predictions = 0
    for row in rows:
        if (_job(row) / "render-receipt.json").is_file():
            frames += receipt(row)["frames"]
            rendered += 1
    if (folder / "freeze.json").is_file():
        stamp = sha(_readonly(folder / "freeze.json"))
        for i, (row, version) in _lanes(rows):
            marker = folder / f"seal-{i:02}.json"
            if marker.is_file():
                _verify(marker, _marker(folder, row, version, stamp, i))
                predictions += 1
    disk = next(p for p in (HOME, *HOME.parents) if p.is_dir())
    return dict(registration=registration.is_file(), selection=selection.is_file(),
                rendered=f"{rendered}/13", frames=frames, predictions=f"{predictions}/26",
                report=(folder / "report.json").is_file(),
                free_GiB=round(shutil.disk_usage(disk).free / 1024**3, 2))


def main():
    commands = dict(prepare=prepare, render=render, evaluate=evaluate, status=status)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=commands)
    result = commands[parser.parse_args().command]()
    if result is not None:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
