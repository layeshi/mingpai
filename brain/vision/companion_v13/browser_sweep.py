"""Measure one live Chrome session at a time without touching a user's viewer."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .browser_report import summarize
from .studio import HOME, ROOT, check, read, seal
from .viewer import BACKENDS, TITLES, development_clips
from brain.vision.companion_viewer import source


def measure(key, out, backend):
    output = out/f"{key}.json"
    trace = out/f"{key}.trace.json"
    if not trace.exists():
        env = dict(os.environ, NODE_PATH=str(ROOT/"build/external-web/node_modules"),
                   LIVE_TEST="timings", CLIP=key, VECLIB_MAXIMUM_THREADS="1")
        # The ephemeral server only sees validated developer videos at startup.
        with (out/f"{key}.log").open("a") as log, subprocess.Popen(
            [sys.executable, "-B", "-m", "brain.vision.companion_v13.viewer",
             "--port", "0", "--backend", backend], cwd=ROOT, env=env,
            stdout=subprocess.PIPE, stderr=log, text=True
        ) as proc:
            try:
                address = proc.stdout.readline().strip()
                check(address.startswith("http://127.0.0.1:"), "failed to start local test viewer")
                run = subprocess.run(["node", "brain/tests/companion_viewer_ui.cjs", address],
                                     cwd=ROOT, env=env, capture_output=True, text=True, timeout=1500)
                log.write(run.stderr)
                check(run.returncode == 0, f"browser failed, see {log.name}")
                data = json.loads(run.stdout)
                check(data["clip"] == key and data["backend"] == backend
                      and data["app"] == "mingju-companion-v1.3-dev", "wrong viewer or clip")
                seal(trace, data)
            finally:
                proc.terminate()
    report = summarize(read(trace), read(source.video(key).with_name("events.json")))
    check(report["clip"] == key and report["backend"] == backend, "incompatible saved trace")
    if output.exists():
        check(read(output) == report, "timing report changed")
    else:
        seal(output, report)
    print(key, report["frames"], report["fps"], report["p95_ms"], report["shown"], report["total"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--clip", choices=[*source.CLIPS, *TITLES], action="append")
    cli.add_argument("--backend", choices=BACKENDS, default="coreml")
    cli.add_argument("--wait-control", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for key in args.clip or TITLES:
        if args.wait_control and key in TITLES:
            while not (HOME/"runs/coreml-control"/(key+".json")).exists():
                time.sleep(10)
        source.CLIPS.update(development_clips())
        check(key in source.CLIPS, "clip not ready")
        measure(key, args.out, args.backend)
