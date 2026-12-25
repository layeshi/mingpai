"""Evaluate Changsha B14 continuation ranking on fresh development walls."""

from screen_balance import screen


def policy(lam, share=100, win=0, high=0, loss=0, risk=0, big=0, claim=0, width=6):
    return [
        width,
        share,
        win,
        high,
        loss,
        0,
        0,
        0,
        0,
        0,
        big,
        risk,
        0,
        0,
        0,
        claim,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        400 + lam,
    ]


if __name__ == "__main__":
    screen(
        "cs5",
        "cs",
        181100000,
        2048,
        [
            "B14",
            policy(1),
            policy(2),
            policy(3),
            policy(2, 80, 30, 60, 120, 40, 40),
            policy(3, 60, 30, 100, 120, 75, 80, 2),
            policy(1, 55, 50, 140, 180, 50, 60, 4),
        ],
    )
