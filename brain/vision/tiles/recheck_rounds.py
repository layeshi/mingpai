"""Repeat V15's pre-registered selection with previously unseen walls."""

import argparse
from pathlib import Path

from reconcile_rounds import challenge
from stay_rounds import choose, main


def select(index, stress):
    if stress:
        return choose(index, 820000, challenge)
    return choose(index, 720000)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--stress", action="store_true")
    cli.add_argument(
        "--indices", type=int, nargs="+", choices=range(8), default=range(8)
    )
    args = cli.parse_args()
    main(args.folder, args.indices, lambda i: select(i, args.stress))
