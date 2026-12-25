"""Matched development screens for the two continuation models and response estimators."""

from screen_balance import screen


def cs(stage=114, jump=0, share=0, width=4, penalty=85, high=70):
    return [
        width,
        0,
        45,
        high,
        135,
        0,
        0,
        0,
        0,
        12,
        0,
        penalty,
        0,
        150,
        450,
        0,
        0,
        0,
        0,
        share,
        100,
        jump,
        0,
        stage,
    ]


def sc(mode=1, risk=-40, win=60, large=100, loss=330, now=0, check=0):
    return [
        100,
        100,
        70,
        350,
        160,
        mode,
        5,
        1,
        win,
        large,
        loss,
        0,
        0,
        check,
        0,
        0,
        now,
        0,
        0,
        0,
        0,
        0,
        40,
        risk,
    ]


if __name__ == "__main__":
    screen(
        "pairs9",
        "sc",
        180140000,
        3072,
        [
            "B14",
            sc(1, 0),
            sc(1, -65),
            sc(2001, 0),
            sc(2002, 0),
            sc(2001, -40, 70, 140, 400, 55, 20),
            sc(2002, -50, 70, 135, 400, 50, 15),
            sc(1, -55, 65, 155, 420, 50, 20),
        ],
    )
    screen(
        "cs3",
        "cs",
        181050000,
        1024,
        [
            "B14",
            cs(0),
            cs(100),
            cs(113, 0, 35),
            cs(114, 0, 35),
            cs(113, 1, 45, 3),
            cs(114, 1, 45, 3),
            cs(114, 1, 70, 3, 130, 115),
        ],
    )
