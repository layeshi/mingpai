from screen_balance import screen
from screen_forecast import sc


def style(k, d=0, h=0, now=0, r=0, kong=0):
    return [
        100,
        100,
        70,
        350,
        160,
        3000 + k,
        5,
        1,
        0,
        h,
        d,
        0,
        0,
        0,
        kong,
        0,
        now,
        0,
        0,
        0,
        0,
        0,
        40,
        r,
    ]


if __name__ == "__main__":
    items = [
        "B14",
        sc(2001, -40, 70, 140, 400, 55, 20),
        sc(2002, 0, 70, 155, 415, 70, 15),
        style(1),
        style(2),
        style(3),
        style(2, 10, 25, 40, -20),
        style(3, 35, 40, 30, 0, 15),
    ]
    screen("pairs10", "sc", 180150000, 6144, items)
