from screen_balance import screen
from screen_trade import style


def option(bits=1, win=0, high=25, loss=10, now=40, r=-20, check=0, kong=0, claim=0):
    p = style(2, loss, high, now, r, kong)
    p[7] = bits
    p[8] = win
    p[13] = check
    p[21] = claim
    return p


if __name__ == "__main__":
    screen(
        "pairs11",
        "sc",
        180170000,
        4096,
        [
            "B14",
            option(),
            option(3),
            option(5),
            option(9),
            option(15),
            option(15, 10, 50, 15, 35, 0, 15, 10),
            option(11, 10, 30, 30, 50, 0, 25, 30, 5),
        ],
    )
