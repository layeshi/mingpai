"""Read process liveness, completed render receipts and prediction counts, never game answers."""
from datetime import datetime
import json
import os
import re
import shutil
import subprocess
import time

from .studio import HOME, read
from .trial import roster, receipt


def agent(name):
    label = f"local.mingju.companion.v13.{name}.{os.getuid()}"
    info = subprocess.run(["launchctl", "list", label], capture_output=True, text=True)
    if info.returncode:
        return dict(label=label, error=info.stderr.strip())
    match = re.search(r'"PID"\s*=\s*(\d+);', info.stdout)
    if match:
        pid = int(match[1])
        proc = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True)
        if name == "browser" or name.endswith("-browser"):
            expected = "browser_sweep"
        else:
            expected = "mini" if name.startswith("mini") else "render" if name == "render" else "trial " + name
        if proc.returncode == 0 and "brain.vision.companion_v13." + expected in proc.stdout:
            return dict(label=label, registered=True, pid=pid, running=True)
        return dict(label=label, error="process identity not verified")
    last = re.search(r'"LastExitStatus"\s*=\s*(-?\d+);', info.stdout)
    return dict(label=label, registered=True, running=False, exit=int(last[1]) if last else None)


def status():
    rows = roster(False) + roster(True)
    total = done = verified = 0
    current = None
    for r in rows:
        job = HOME/r["group"]/r["clip"]
        state = read(job/"status.json")
        total += r["frames"]
        done += state["done"]
        if (job/"render-receipt.json").exists():
            receipt(r)
            verified += 1
        elif not current:
            current = dict(name=r["name"], state=state["state"], done=state["done"],
                           frames=r["frames"], error=state.get("error", ""))
    trials = {}
    for stage in ("baseline", "coreml-control", "grip-test", "recovery-test", "finder-test", "kong-check", "candidate", "blind"):
        folder = HOME/"runs"/stage
        trials[stage] = dict(seals=len(list(folder.glob("seal-*.json"))),
                             report=(folder/"report.json").exists())
    agents = [agent(k) for k in ("render", "baseline", "coreml-control", "browser", "grip-test")]
    for k in ("recovery-test", "finder-test", "kong-check", "candidate", "blind"):
        if (HOME/(k+".plist")).exists():
            agents.append(agent(k))
    for k in ("recovery", "finder"):
        if (HOME/("browser-"+k+".plist")).exists():
            agents.append(agent(k+"-browser"))
    mini = HOME/"mini"
    remote = None
    if (mini/"assignments.json").exists():
        agents.append(agent("mini"))
        remote = dict(installed=[r["name"] for r in rows if (mini/(r["clip"]+".json")).exists()])
        staged = set()
        for ticket in mini.glob("incoming-*/receipt.json"):
            try:
                staged.add(read(ticket)["clip"])
            except (FileNotFoundError, json.JSONDecodeError):
                pass  # Concurrent extraction or cleanup. Poll again on the next snapshot.
        remote["in_staging"] = [r["name"] for r in rows if r["clip"] in staged
                                and r["name"] not in remote["installed"]]
        if (mini/"progress.json").is_file():
            poll = read(mini/"progress.json")
            age = round(time.time() - poll["checked"])
            # Remote frames do not enter the local counter until the host installs them.
            complete = poll["state"] == "done" and poll["name"] in remote["installed"]
            remote.update(last_poll=poll, age_seconds=age, stale=not complete and
                          (age > 90 or not agents[-1].get("running")))
    extra = HOME/"mini-extra"
    if (extra/"collect.plist").exists():
        agents.append(agent("mini-extra"))
        remote["extra"] = dict(installed=[r["name"] for r in rows if (extra/(r["clip"]+".json")).exists()])
        if (extra/"progress.json").is_file():
            poll = read(extra/"progress.json")
            age = round(time.time()-poll["checked"])
            complete = poll["state"] == "done" and poll["name"] in remote["extra"]["installed"]
            remote["extra"].update(last_poll=poll, age_seconds=age, stale=not complete and
                                   (age > 90 or not agents[-1].get("running")))
    return dict(as_of=datetime.now().astimezone().isoformat(timespec="seconds"),
                agents=agents, mini=remote,
                browser_reports=sorted(p.stem for p in (HOME/"browser-long").glob("*.json")
                                       if not p.name.endswith(".trace.json")),
                grip_reports=sorted(p.stem for p in (HOME/"browser-grip").glob("*.json")
                                    if not p.name.endswith(".trace.json")),
                current=current, rendered_frames=done, total_frames=total,
                verified_games=verified, total_games=len(rows), trials=trials,
                free_gib=round(shutil.disk_usage(HOME).free / 2**30, 2))


if __name__ == "__main__":
    print(json.dumps(status(), ensure_ascii=False, indent=2))
