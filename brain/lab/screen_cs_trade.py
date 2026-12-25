from screen_balance import screen


def style(k, win, high, risk, pung=0, chi=0, amount=0):
    return [
        6,
        amount,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        win,
        high,
        risk,
        0,
        75,
        300,
        pung,
        chi,
        1,
        100,
        0,
        0,
        0,
        0,
        200 + k,
    ]


if __name__ == "__main__":
    items = [
        "B14",
        style(0, 0, 0, 0),
        style(1, 0, 0, 0, amount=100),
        style(2, 0, 0, 0, amount=100),
        style(1, 10, 130, 75, 4, -4, 55),
        style(0, 28, 160, 135, 6, -6),
        style(0, 25, 240, 165, 9, -12),
        style(2, 18, 165, 80, 8, -5, 50),
    ]
    screen("cs4", "cs", 181080000, 1536, items)
