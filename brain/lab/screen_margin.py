"""Check modest simultaneous shifts in Sichuan high-win and defensive weights."""

from pathlib import Path
import sys
from screen_combined import evaluate
from screen_preference import arms


def adjust(index, mix, win, big, loss, cost, risk):
    w = arms("sc")[index]
    w[22] = mix
    w[8:12] = [win, big, loss, cost]
    w[16] = risk
    return w


if __name__ == "__main__":
    root = Path("build/b15")
    candidates = [
        arms("sc")[1],
        adjust(1, 100, 15, 35, 65, 10, 10),
        adjust(1, 100, 18, 50, 100, 25, 20),
        adjust(1, 80, 12, 34, 80, 20, 24),
        adjust(1, 120, 25, 45, 100, 15, 32),
        adjust(2, 80, 12, 52, 90, 20, 15),
        adjust(3, 65, 24, 82, 0, 10, 5),
        adjust(5, 35, 50, 0, 135, 20, 30),
    ]
    evaluate(Path(sys.argv[1]), root / "margin-sc", "sc", 180450000, 12288, candidates)
