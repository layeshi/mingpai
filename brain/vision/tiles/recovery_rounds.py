"""Pre-register two independent regular batches and one targeted V16 batch."""

import argparse
from pathlib import Path

from reconcile_rounds import challenge
from stay_rounds import choose, main

STARTS = {"rounds": 1120000, "repeat": 1220000, "stress": 1320000}


def targeted(index, plan):
    events = plan["events"]
    calls = [e for e in events if e["action"] in ("CHI", "PENG")]
    if (
        not calls
        or sum(e["action"] == "PLAY" for e in events) < 8
        or not any(e["action"] in ("HU", "SELF") for e in events)
    ):
        return None
    seat = plan["config"]["seat"]
    finish = plan["duration"]
    if index == 0:
        # An earlier pung next to a second group, with no genuine added kong.
        if any(e["action"] == "UPGRADE" for e in events):
            return None
        for a in calls:
            if a["seat"] == seat or a["action"] != "PENG":
                continue
            if any(
                b["seat"] == a["seat"] and a["end"] < b["end"] < finish - 4
                for b in calls
            ):
                return plan
    elif index == 1:
        if any(e["action"] == "UPGRADE" and e["end"] + 4 < finish for e in events):
            return plan
    elif index == 2:
        own = [e for e in calls if e["seat"] == seat]
        if len(own) >= 2 and own[1]["end"] + 5 < finish:
            return plan
    elif index == 4:
        for e in calls:
            if e["action"] == "CHI" and e["seat"] != seat and e["end"] + 6 < finish:
                plan["glances"] = [[e["time"] - 0.1, e["time"] + 2.6, 18, 55]]
                return plan
    else:
        # A different copy in hand / river, a sustained turn and an exchange.
        return challenge(2 if index == 5 else index, plan)
    return None


def select(index, group):
    return choose(index, STARTS[group], targeted if group == "stress" else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("group", choices=STARTS)
    cli.add_argument(
        "--indices", type=int, nargs="+", choices=range(8), default=range(8)
    )
    args = cli.parse_args()
    main(args.folder, args.indices, lambda i: select(i, args.group))
