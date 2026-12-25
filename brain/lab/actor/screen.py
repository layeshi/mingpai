"""Direct actor checkpoints compared with established policies on fresh walls."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from screen_combined import evaluate
from screen_contrast import parent

if __name__ == "__main__":
    tag = sys.argv[2]
    mode, first = {
        "actor-il": (781, 183220000),
        "actor-rl": (782, 183240000),
        "actor-series": (785, 183260000),
        "actor-paired": (787, 183360000),
    }[tag]
    arms = [parent(), [0] * 23 + [781]]
    for k in [785, 786, 787] if mode == 787 else range(782, mode + 1):
        arms.append([0] * 23 + [k])
    evaluate(
        Path(sys.argv[1]),
        Path("build/b15") / (tag + "-test"),
        "cs",
        first,
        8192 if mode >= 785 else 4096,
        arms,
        workers=6,
    )
