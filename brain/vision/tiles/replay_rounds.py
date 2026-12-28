"""V18 registered sample. One regular batch with all eight viewpoints."""

import argparse
from pathlib import Path

from stay_rounds import choose, main

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--safety", action="store_true", help="独立的复盘修订检查")
    args = cli.parse_args()
    start = 1820000 if args.safety else 1720000
    main(args.folder, range(8), lambda i: choose(i, start))
