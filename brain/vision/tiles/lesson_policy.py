"""Version checks and an offline counterfactual for the legacy five-field API."""

import argparse
import json
import subprocess
from pathlib import Path

# The old schema does not encode these observations. Unset is not zero.
REQUIRED = {
    ("cs-v2", "CS2"): (
        "phase",
        "tile",
        "left",
        "river",
        "dealer",
        "lockedSeats",
        "passedValue",
    ),
    ("sc-v1", "B15"): ("phase", "tile", "left", "river", "lackBySeat", "retired"),
}


def eligibility(rule, policy):
    if policy == "B10" and rule in ("cs-v1", "cs-v2", "sc-v1"):
        return {"enabled": True, "reason": "", "missing": []}
    needed = REQUIRED.get((rule, policy))
    return {
        "enabled": False,
        "reason": "incomplete_view" if needed else "rule",
        "missing": list(needed or ()),
    }


def audit(binary):
    from public_audit import CACHE, checked_inputs, read

    games = [g for g, _ in checked_inputs(False) if g["group"] == "regular"]
    walls = [
        read(CACHE / g["batch"] / g["clip"] / "plan.json")["record"]["wall"]
        for g in games
    ]
    assert len({tuple(w) for w in walls}) == len(walls) == 16
    data = "".join(" ".join(map(str, w)) + "\n" for w in walls)
    results = json.loads(subprocess.check_output([binary], input=data, text=True))
    for rule, policy in REQUIRED:
        result = results[rule + "/" + policy]
        assert (
            result["games"] == len(walls)
            and 0 <= result["different"] <= result["comparable"]
        )
        result.update(eligibility(rule, policy))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("binary", type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.binary), indent=2))
