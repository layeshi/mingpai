"""Replicate fixed seats and conditional effects with the original executable."""

import json
import sys
from pathlib import Path

from screen_position import evaluate, option
from train_regional import digest

if __name__ == "__main__":
    binary = Path(sys.argv[1])
    source = json.loads(
        Path("brain/evidence/b15/position-test/comparison.json").read_text()
    )
    assert digest(binary) == source["binary"]
    items = [option(), option(100, 1), option(100)]
    assert items == [source["items"][j] for j in (1, 3, 2)]
    evaluate(
        binary,
        Path("build/b15/position-repeat"),
        "cs",
        183730000,
        12288,
        items,
        workers=6,
    )
