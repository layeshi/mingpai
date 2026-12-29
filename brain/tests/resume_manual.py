"""Post-score regression of manual edits, including a deliberate wrong confirmation."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "brain/vision/tiles"))
from assessment import read, saved
from resume_score import jobs, score, signals_for


def run():
    details = []
    for item in jobs():
        seed = item[1]["seed"]
        if seed not in (2770338, 2820014, 1740862, 1640169):
            continue
        signals, job = signals_for(item)
        plan = read(job / "plan.json")
        missing = next(
            (
                e["code"]
                for e in plan["events"]
                if e["action"] == "LACK" and e["seat"] == plan["config"]["seat"]
            ),
            "",
        )
        output = json.loads(
            subprocess.check_output(
                ["node", Path(__file__).with_suffix(".cjs"), str(seed), missing],
                input=signals,
            )
        )
        game = score(job, output)
        modes = {
            k: {
                "edits": d["edits"],
                "valid": [t["frame"] for t in game["turns"] if t[k]["ok"]],
                "wrong": [t["frame"] for t in game["turns"] if t[k]["wrong"]],
            }
            for k, d in output.items()
        }
        if seed == 2770338:
            assert (
                modes["openingOnly"]["valid"] == [233]
                and modes["intervalOnly"]["valid"] == []
            )
            assert modes["both"]["valid"] == [233, 337, 415]
        assert not modes["auto"]["wrong"]
        print(seed, modes)
        details.append({"seed": seed, "modes": modes})
    assert len(details) == 4
    saved(ROOT / "brain/evidence/vision-joint/manual.json", details)


if __name__ == "__main__":
    run()
