"""Pre-select the two independent V15 cohorts without reading any observer output."""

import argparse
import itertools
from pathlib import Path

from stay_rounds import choose, main


def challenge(index, plan):
    events = plan["events"]
    seat = plan["config"]["seat"]
    finish = plan["duration"]
    calls = [e for e in events if e["action"] in ("CHI", "PENG")]
    plays = [e for e in events if e["action"] == "PLAY"]
    if (
        not calls
        or len(plays) < 8
        or not any(e["action"] in ("HU", "SELF") for e in events)
    ):
        return None
    if index in (0, 1):
        # Establish a visible set before turning away and looking back.
        for e in calls:
            t = e["end"]
            if e["seat"] == seat and t + 10 < finish and e["action"] == "PENG":
                plan["glances"] = [
                    [t - 1.2, t + 1.7, 50, -21],
                    [t + 1.7, t + 5.9, 21, 33],
                    [t + 5.9, t + 8.9, 48, -22],
                ]
                return plan
    if index in (2, 3):
        # A different physical copy must remain in a river or in our hand.
        wall = plan["record"]["wall"]
        for e in calls:
            source = e["tiles"][0]
            t = e["end"]
            if t + 4 > finish:
                continue
            for i, track in enumerate(plan["tracks"]):
                if i in e["tiles"] or wall[i] != wall[source]:
                    continue
                if any(
                    b <= t
                    and (n + 1 == len(track) or track[n + 1][0] > t + 2)
                    and (
                        zone == "river"
                        if index == 2
                        else zone == "hand" and who == seat
                    )
                    for n, (_, b, who, zone, *_) in enumerate(track)
                ):
                    return plan
    if index in (4, 5):
        # Briefly lose sight of the claimed tile, then return to the receiver.
        for e in calls:
            if e["seat"] != seat and e["end"] + 5 < finish:
                yaw = 55 if index == 4 else -55
                plan["glances"] = [[e["time"] - 0.1, e["time"] + 2.6, 18, yaw]]
                return plan
    if index == 6:
        # A long, sustained side view after two successive plays. The first
        # tile stays in the river. Measure the actual gap from rendered labels.
        for a, b in itertools.pairwise(plays):
            t = b["end"] + 1
            i = a["tiles"][0]
            pos = plan["tracks"][i][-1]
            if (
                a["seat"] != b["seat"]
                and pos[3] == "river"
                and t + 37 < finish
                and b["end"] - a["end"] <= 9
            ):
                yaw = -55 if pos[4][0] > 0 else 55
                plan["glances"] = [[t, t + 33, 20, yaw]]
                return plan
    if index == 7:
        for e in events:
            if e["action"] == "SWAP":
                t = e["end"]
                plan["glances"] = [
                    [t - 1.8, t + 1.1, 22, -29],
                    [t + 1.1, t + 4.2, 54, 0],
                ]
                return plan
    return None


def select(index, stress):
    if stress:
        return choose(index, 620000, challenge)
    return choose(index, 520000)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--stress", action="store_true")
    cli.add_argument(
        "--indices", type=int, nargs="+", choices=range(8), default=range(8)
    )
    args = cli.parse_args()
    main(args.folder, args.indices, lambda i: select(i, args.stress))
