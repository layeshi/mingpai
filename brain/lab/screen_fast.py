"""Compare fast hand estimators under a common six-action proposal."""

from screen_balance import screen


def policy(mode, w=0, high=0, loss=0):
    return [
        6,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        w,
        high,
        loss,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        mode,
    ]


if __name__ == "__main__":
    screen(
        "cs6",
        "cs",
        181160000,
        1536,
        [
            "B14",
            policy(0),
            policy(501),
            policy(502),
            policy(503),
            policy(502, 20, 85, 115),
            policy(503, 20, 85, 115),
        ],
    )
