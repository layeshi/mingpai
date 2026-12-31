"""Dispatch whole registered recordings to the LAN renderer; keep recognition and scoring local."""
import argparse
import fcntl
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from .studio import HOME, META, check, generate, read, seal, sha
from .trial import SELECTION, roster
import audit

MINI = HOME / "mini"


def command(args, *parts):
    root = "companion-v13-extra" if getattr(args, "extra", False) else "companion-v13"
    return ["ssh", "-o", "ProxyCommand=none", "-o", "ProxyJump=none",
            "-o", "StrictHostKeyChecking=yes", "-o", "BatchMode=yes",
            "-o", "HostKeyAlias="+args.alias, "-o", "ConnectTimeout=10",
            "-S", args.socket, args.host, "cd ~/AI-glass-render/"+root+" &&", *parts]


def request(args, *parts, payload=b"", timeout=120):
    for attempt in range(5):
        try:
            return subprocess.run(command(args,*parts), input=payload, capture_output=True,
                                  check=True, timeout=timeout).stdout
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            if payload or attempt == 4 or getattr(exc, "returncode", 255) != 255:
                raise
            print("reconnecting to worker", attempt + 1, flush=True)
            time.sleep(15)


def job(row):
    return HOME / row["group"] / row["clip"]


def untouched(row):
    folder = job(row)
    state = read(folder/"status.json")
    return (state["state"] == "queued" and state["done"] == 0 and
            not any(p.name not in {*META, "status.json", ".DS_Store"} for p in folder.iterdir()))


def package(row):
    check(untouched(row), "not an untouched job")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name in ("plan.json", "settings.json"):
            path = job(row)/name
            check(sha(path) == row["meta"][name], "input changed")
            tar.add(path, arcname=name)
    return buf.getvalue()


def extract(payload, stage):
    # Reject unregistered members, links, duplicates, and unbounded output sizes.
    sizes = {"video.mp4": 500*1024**2, "frames.jsonl": 150*1024**2, "receipt.json": 4096}
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:") as tar:
        for member in tar:
            check(member.name in sizes and member.isfile()
                  and 0 < member.size <= sizes[member.name], "unexpected worker output")
            sizes.pop(member.name)
            with (stage/member.name).open("xb") as f:
                shutil.copyfileobj(tar.extractfile(member), f)
    check(not sizes, "incomplete worker output")


def verify(row, stage):
    for name in META:
        p = job(row)/name
        check(sha(p) == row["meta"][name], "metadata drift")
        os.link(p, stage/name)
    ticket = read(stage/"receipt.json")
    outputs = {n:sha(stage/n) for n in ("video.mp4","frames.jsonl")}
    check(ticket["clip"] == row["clip"] and ticket["outputs"] == outputs, "invalid render receipt")
    check(__debug__, "native validator requires assertions")
    result = audit.validate(stage)
    check(result["frames"] == row["frames"] and result["tiles"] == 108*row["frames"]
          and not result["wall_faces"], "invalid recording")
    return ticket


def reserve_and_install(row, stage, ready, cancel):
    # The original local renderer owns this lock while producing a whole game.
    # If it reaches our predecessor, take the next turn before it starts this job.
    # Only promote complete output; the local controller still validates and seals it.
    with (HOME/"render.lock").open("a") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX)
        while not ready.wait(2):
            if cancel.is_set():
                return
        if cancel.is_set():
            return
        check(untouched(row), "local renderer has taken over; refusing to overwrite")
        ticket = read(stage/"receipt.json")
        for n in ["video.mp4","frames.jsonl"]:
            check(sha(stage/n) == ticket["outputs"][n], "staged recording changed")
        for n in ["video.mp4","frames.jsonl"]:
            os.link(stage/n, job(row)/n)
        generate.update(job(row), state="done", done=row["frames"], error="", renderer="mini")
        seal(MINI/(row["clip"]+".json"), ticket)
        print("installed", row["name"], flush=True)


def progress(args, row):
    key = row["clip"]
    raw = request(args, "if test -s jobs/"+key+"/status.json; then ./worker status", key, "; fi")
    if not raw:
        return None
    info = json.loads(raw)
    check(info["id"] == key and info["frames"] == row["frames"] and
          0 <= info["done"] <= info["frames"], "wrong remote job")
    return info


def run(args):
    rows = roster(False) + roster(True)
    selection = read(MINI/"assignments.json")
    keys = selection["clips"]
    chosen = [next(r for r in rows if r["clip"] == k) for k in keys]
    if args.extra:
        check(not set(keys).intersection(read(HOME/"mini"/"assignments.json")["clips"]),
              "additional jobs overlap original assignment")
    check(selection["selection"] == SELECTION and len(set(keys)) == len(keys)
          and selection["order"] == [r["name"] for r in chosen]
          and all(rows.index(r) > 0 for r in chosen), "assignment mismatch")
    check(request(args,"./worker check").decode().startswith("OK "), "worker check failed")
    check(request(args,"shasum -a 256 verified.json").decode().split()[0] == sha(MINI/"verified.json"),
          "remote allow list drift")
    pending = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for row in chosen:
            key = row["clip"]
            if (MINI/(key+".json")).exists():
                continue
            index = rows.index(row)
            state = progress(args, row)
            if state is None:
                # Do not start a new remote recording if the local queue is nearly there.
                left = [read(job(r)/"status.json") for r in rows[:index]]
                headroom = sum(x["frames"]-x["done"] for x in left)
                if not untouched(row) or headroom < row["frames"]*1.5:
                    print("retained locally", row["name"], headroom, flush=True)
                    continue
                try:
                    print(request(args, "./worker submit", key, payload=package(row)).decode().strip(), flush=True)
                except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                    # Never resubmit a non-idempotent transfer blindly.
                    if not progress(args, row):
                        raise
            ready, cancel, future = Event(), Event(), None
            stage = Path(tempfile.mkdtemp(dir=MINI, prefix="incoming-"))
            def reserve():
                return pool.submit(reserve_and_install, row, stage, ready, cancel)
            try:
                while True:
                    state = progress(args, row)
                    check(state and state["state"] in ("running","queued","done"), state)
                    generate.write(MINI/"progress.json", dict(name=row["name"], checked=time.time(), **state))
                    if state["state"] == "done" and request(args, "test ! -s jobs/"+key+"/receipt.json || echo ready").strip():
                        break
                    if future is None and read(job(rows[index-1])/"status.json")["state"] == "running":
                        future = reserve()
                    time.sleep(20)
                extract(request(args,"./worker fetch",key,timeout=300),stage)
                verify(row,stage)
                ready.set()
                pending.append((future or reserve(),stage))
                print("verified",row["name"],flush=True)
            except BaseException:
                cancel.set()
                raise
            for task, _ in pending:
                if task.done():
                    task.result()
        for task, stage in pending:
            task.result()
            for name in (*META,"receipt.json","video.mp4","frames.jsonl"):
                (stage/name).unlink()
            stage.rmdir()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("host", "alias", "socket"):
        cli.add_argument("--"+arg, required=True)
    cli.add_argument("--extra", action="store_true")
    args = cli.parse_args()
    if args.extra:
        MINI = HOME / "mini-extra"
    with (MINI/"collect.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
