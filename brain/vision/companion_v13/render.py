"""Resume the registered v1.3 queue in order and validate every native frame."""
import fcntl
from pathlib import Path

from .studio import HOME, FORMAT, META, check, generate, read, runtime, seal, sha, slots
import audit


def verify_inputs(row, job, registration):
    check(runtime() == registration["runtime"], "studio source or judge changed")
    check(row["meta"] == {n: sha(job/n) for n in META}, "render inputs changed")
    cfg = read(job / "settings.json")
    check(cfg["format"] == FORMAT and cfg["frames"] == row["frames"], "bad render settings")


def process(row, registration):
    job = HOME / row["group"] / row["clip"]
    verify_inputs(row, job, registration)
    receipt = job / "render-receipt.json"
    if not receipt.exists():
        print("render", row["name"], job.name, row["frames"], flush=True)
        generate.render(job)
        state = read(job / "status.json")
        check(state["state"] == "done", state)
        verify_inputs(row, job, registration)
        check(__debug__, "studio validator requires assertions")
        result = audit.validate(job)
        check(result["frames"] == row["frames"] and result["tiles"] == 108*row["frames"]
              and result["wall_faces"] == 0, "studio validation failed")
        seal(receipt, dict(clip=job.name, frames=row["frames"], tiles=result["tiles"],
                           selection=sha(HOME/"selection"/(row["name"]+".json")),
                           outputs={n:sha(job/n) for n in ("video.mp4","frames.jsonl")}))
    stamp = read(receipt)
    check(stamp["selection"] == sha(HOME/"selection"/(row["name"]+".json")) and
          stamp["outputs"] == {n:sha(job/n) for n in ("video.mp4","frames.jsonl")}, "receipt changed")
    print("validated", row["name"], job.name, stamp["frames"], flush=True)


def main():
    registration = read(HOME/"registration.json")
    generate.JOBS = HOME
    with (HOME/"queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for group, name, *_ in slots():
            path = HOME/"selection"/(name+".json")
            row = read(path)
            check(row["group"] == group and row["name"] == name, "wrong slot")
            if group == "blind":
                check(row in read(HOME/"selection.json"), "missing locked selection")
            process(row, registration)


if __name__ == "__main__":
    main()
