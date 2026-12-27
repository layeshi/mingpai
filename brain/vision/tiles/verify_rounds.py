"""Two regular batches and one targeted batch, chosen before V17 inference."""

import argparse
from pathlib import Path

from recovery_rounds import targeted
from stay_rounds import choose, main
from plan import code_at

STARTS = {"rounds": 1420000, "repeat": 1520000, "stress": 1620000}


def scenario(index, plan):
    if index != 0:
        return targeted(index, plan)
    # Include a far-side group of low numbers in characters. Do not select
    # for any particular recognition outcome or for its visibility.
    seat = plan["config"]["seat"]
    events = plan["events"]
    wall = plan["record"]["wall"]
    if (
        sum(e["action"] == "PLAY" for e in events) >= 8
        and any(e["action"] in ("HU", "SELF") for e in events)
        and any(
            e["action"] in ("PENG", "CHI")
            and (e["seat"] - seat) % 4 == 2
            and any(code_at(wall, i) in ("W1", "W2") for i in e["tiles"])
            and e["end"] + 4 < plan["duration"]
            for e in events
        )
    ):
        return plan


def select(index, group):
    return choose(index, STARTS[group], scenario if group == "stress" else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("group", choices=STARTS)
    cli.add_argument(
        "--indices", type=int, nargs="+", choices=range(8), default=range(8)
    )
    args = cli.parse_args()
    main(args.folder, args.indices, lambda i: select(i, args.group))
