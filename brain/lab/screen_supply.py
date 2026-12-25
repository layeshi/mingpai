"""Compare posterior wall, release, hazard, and short release estimates."""

from screen_balance import screen
from screen_fast import policy

if __name__ == "__main__":
    screen(
        "cs7",
        "cs",
        181180000,
        2048,
        ["B14", policy(0), *[policy(k) for k in range(601, 606)]],
    )
