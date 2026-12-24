"""Centimetres, right-handed world. East sits at -Y. Tile IDs are original wall offsets."""

import json, math
from pathlib import Path
from math import pi, sin, cos
import numpy as np

root = Path(__file__).resolve().parents[2]
fixture = json.loads((root / "brain/fixtures/regional/cs.json").read_text())
wall = fixture["wall"]
assert (
    fixture["moves"][7][3] == "PLAY W9"
    and fixture["moves"][8][0] == "PENG"
    and fixture["moves"][9][0] == "PLAY T9"
)


def code(i):
    return "WBT"[wall[i] // 9] + str(1 + wall[i] % 9)


def rot(a):
    return np.array([[cos(a), -sin(a), 0], [sin(a), cos(a), 0], [0, 0, 1.0]])


def rx(a):
    return rot(a)[[2, 0, 1]][:, [2, 0, 1]]


def ease(a, b, x):
    u = max(0, min(1, (x - a) / (b - a)))
    return u * u * (3 - 2 * u)


def tween(t, keys):
    p = np.array(keys[0][1:], float)
    for a, b in zip(keys, keys[1:]):
        p += ease(a[0], b[0], t) * (np.array(b[1:]) - a[1:])
    return p


UP = -pi / 2
D = 3.03
H = 4.2
B = 2.22
Z = B / 2
# id, seat, region, x,y,z, roll about x, yaw
table = {}


def put(i, s, r, x, y, z, a=0, o=0):
    assert i not in table
    table[i] = (s, r, np.array([x, y, z, a, o], float))


def layout():
    for s in range(4):
        h = list(range(s * 13, s * 13 + 13)) + [52 + s]
        discard = next(i for i in h if code(i) == ["B9", "B4", "B5", "W9"][s])
        h.remove(discard)
        h.sort(key=lambda i: wall[i])
        if s == 0:
            h.sort(key=lambda i: (code(i) != "W9", wall[i]))
            put(discard, s, "river", 3.7, -10.7, Z, UP, 0.13)
        if s == 1:
            put(discard, s, "river", 12.6, 2.1, Z, UP, 1.67)
        if s == 2:
            put(discard, s, "river", -1, 10.7, Z, UP, 3.04)
        if s == 3:
            put(discard, s, "hand", -34, -22.3, 2.1, 0, -pi / 2)
        for j, i in enumerate(h):
            pos = rot(s * pi / 2) @ [
                (j - 6) * 3.12 + (0.24 if j > 4 else 0),
                -34 + 0.06 * sin(i),
                2.1,
            ]
            put(i, s, "hand", *pos, 0, (s if s < 3 else -1) * pi / 2 + 0.009 * sin(j))
    for j in range(52):
        seat = 2 if j < 28 else 1
        x = ((j // 2 - 6.5) if j < 28 else (j // 2 - 19.5)) * 3.065
        p = rot(seat * pi / 2) @ [x, -24.7, Z + (1 - j % 2) * B]
        put(j + 56, -1, "wall", *p, pi / 2, seat * pi / 2)


layout()
assert len(table) == 108 and [wall.count(k) for k in range(27)] == [4] * 27
nine = next(i for i, (s, r, p) in table.items() if s == 3 and code(i) == "W9")
pair = sorted([i for i in range(13) if code(i) == "W9"])
bamboo = next(i for i in range(13) if code(i) == "T9")


# tile transfers, with endpoints on the felt
def state(i, t):
    s, r, p = table[i]
    if i == nine:
        p = tween(
            t,
            [
                (4.2, *p),
                (4.56, -32, -22.3, 7, -0.16, -1.57),
                (5.14, -15, -14, 4, UP, -1.34),
                (5.39, -13.3, -13.5, Z, UP, -1.34),
                (5.61, -12.4, -13.2, Z, UP, -1.31),
                (6.74, -12.4, -13.2, Z, UP, -1.31),
                (7.04, -13.4, -14, 6.7, UP, -1.23),
                (7.67, -29.3, -31.6, 5, UP, -0.1),
                (7.96, -30.4, -33, Z, UP, 0),
            ],
        )
        r = (
            "hand"
            if t < 4.2
            else "flight"
            if t < 5.39
            else "river"
            if t < 6.74
            else "flight"
            if t < 7.96
            else "meld"
        )
        if t >= 6.74:
            s = 0
    if i in pair:
        k = pair.index(i)
        p = tween(
            t,
            [
                (9.0, *p),
                (9.4, p[0], -32, 8.5, -0.23, 0),
                (9.88, -27.28 + k * 3.12, -32.7, 5.2, UP, 0),
                (10.23, -27.28 + k * 3.12, -33, Z, UP, 0),
            ],
        )
        r = "hand" if t < 9 else "flight" if t < 10.23 else "meld"
    if i == bamboo:
        p = tween(
            t,
            [
                (11.64, *p),
                (12.04, 19.25, -31, 8, -0.07, 0),
                (12.58, 10.4, -15.3, 4, UP, 0.21),
                (12.83, 9, -12.2, Z, UP, 0.18),
                (13.05, 8.4, -10.7, Z, UP, 0.15),
            ],
        )
        r = "hand" if t < 11.64 else "flight" if t < 12.83 else "river"
    return s, r, p


# seat, anatomical side (-1 right), tile, grip, release
takes = [
    (3, -1, nine, 4.2, 5.39),
    (0, 1, nine, 6.74, 7.96),
    (0, 1, pair[0], 9, 10.23),
    (0, -1, bamboo, 11.64, 12.83),
]


def grip(s, side, t):
    # Keep the wrist aloft between placing North's discard and taking the pair.
    if s == 0 and side == 1 and 8.17 < t < 8.79:
        k = ease(8.17, 8.79, t)
        p = state(nine, 7.96)[2].copy()
        q = state(pair[0], 9)[2].copy()
        q[0] += 1.56
        p = p * (1 - k) + q * k
        p[2] += 6 * ease(7.96, 8.42, t) * (1 - ease(8.60, 9, t))
        return p, 0.985, 0, False
    for seat, hand, i, a, b in takes:
        if (seat, hand) != (s, side) or not a - 0.84 < t < b + 0.84:
            continue
        p = state(i, max(a, min(b, t)))[2].copy()
        if i == pair[0]:
            p[0] += 1.56
        u = ease(a - 0.84, a - 0.16, t) * (1 - ease(b + 0.16, b + 0.84, t))
        g = ease(a - 0.22, a, t) * (1 - ease(b, b + 0.23, t))
        p[2] += max(0, 1 - ease(a - 0.40, a, t)) * 6 + ease(b, b + 0.46, t) * 6
        return p, u, g, i == pair[0]
    return None


def pov(t):
    # Glasses are worn slightly to the right of the nose.
    x, y, z, pitch, yaw, roll = tween(
        t,
        [
            (0, 2, -54, 46, 61, 1, -1),
            (1, 1, -55, 46, 57, 2, 0.6),
            (2.28, 1, -56, 49, 10, 1, -0.6),
            (2.86, 0, -56, 49, 11, -2, 0.1),
            (3.79, -3, -55, 48, 27, -36, -3),
            (4.51, -3, -55, 48, 34, -36, -2),
            (5.6, -1, -54, 46, 46, -14, 0.7),
            (6.5, -1, -54, 45, 49, -14, 0.7),
            (7.95, -3, -55, 44, 55, -29, -1.5),
            (8.63, -2, -55, 45, 59, -23, -0.4),
            (10.32, -3, -55, 45, 56, -28, -1),
            (11.5, 2, -55, 46, 59, 15, 2),
            (11.91, 2, -55, 46, 56, 17, 1),
            (12.96, 2, -55, 47, 44, 8, -0.5),
            (14.15, 1, -56, 46, 56, 1, 0.2),
            (15, 1, -56, 47, 54, 0, -0.6),
        ],
    )
    incline = ease(20, 55, pitch)
    pitch -= incline * 8
    y -= incline * 5
    z -= incline * 6
    pitch += 0.4 * sin(3 * t) + 0.08 * sin(17 * t)
    yaw += 0.35 * sin(4 * t + 0.4) + 0.09 * sin(13 * t)
    return (x + 0.17 * sin(5 * t), y + 0.23 * sin(2 * t), z + 0.19 * cos(3 * t)), rot(
        -math.radians(yaw)
    ) @ rx(math.radians(90 - pitch)) @ rot(math.radians(roll))


# The historical acceptance shot remains runnable without a generated plan.
import os

performance = None
if os.environ.get("MINGJU_SHOT"):
    from trajectory import Performance

    performance = Performance(json.loads(Path(os.environ["MINGJU_SHOT"]).read_text()))
    fixture = performance.plan["record"]
    wall = fixture["wall"]
    table = range(108)
    takes = performance.holds
    pair = [-1]
    if performance.cfg["style"] == "ocean":
        D, H, B = (v * 38 / 42 for v in (D, H, B))
    state = performance.state
    grip = performance.grip

    def pov(t):
        x, y, z, pitch, yaw, roll = performance.view(t)
        return (x, y, z), rot(-math.radians(yaw)) @ rx(math.radians(90 - pitch)) @ rot(
            math.radians(roll)
        )
