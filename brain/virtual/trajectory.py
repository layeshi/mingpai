"""Continuous evaluation of a recorded physical performance, independent of render rate."""

from bisect import bisect_right
from math import pi, cos, sin
import random
import numpy as np


def smooth(a, b, t):
    u = max(0, min(1, (t - a) / (b - a)))
    return u * u * (3 - 2 * u)


class Performance:
    def __init__(self, plan):
        self.plan = plan
        self.tracks = plan["tracks"]
        self.begins = [[q[0] for q in row] for row in self.tracks]
        self.holds = plan["holds"]
        self.cfg = plan["config"]
        self.seat = self.cfg["seat"]
        self.look = []
        r = random.Random(self.cfg["camera"])
        for event in plan["events"]:
            s = event["seat"]
            v = (s - self.seat) % 4 if s >= 0 else -1
            op = event["action"]
            yaw = {-1: 0, 0: 0, 1: 27, 2: 0, 3: -27}[v]
            pitch = {-1: 37, 0: 52, 1: 34, 2: 26, 3: 34}[v]
            if op in ("SELF", "HU", "SHOW", "END", "SORT"):
                pitch += 3
            if op == "RISE":
                pitch = 30
            if op in ("DRAW", "PLAY", "DEAL") and r.random() < 0.24:
                yaw = 0
                pitch = r.choice([51, 12, 42])
            if op == "PLAY" and v == 0:
                dest = self.tracks[event["tiles"][0]][-1][4]
                yaw = dest[0] * 0.45
            if op in ("PENG", "CHI", "BU", "OPEN", "GANG") and v == 0:
                yaw = -19
            self.look.append(
                [
                    max(0, event["time"] - 0.48),
                    r.uniform(-2, 2),
                    r.uniform(-62, -56),
                    r.uniform(40, 46),
                    pitch + r.uniform(-4, 3),
                    yaw + r.uniform(-6, 6),
                    r.uniform(-2.6, 2.6),
                ]
            )
        self.times = [x[0] for x in self.look]
        self.phase = r.uniform(0, 2 * pi)

    def state(self, i, t):
        j = max(0, bisect_right(self.begins[i], t) - 1)
        row = self.tracks[i]
        a, b, s, zone, p, h, sway = row[j]
        if t >= b or not j:
            return s, zone, np.array(p, dtype=float)
        src = np.array(row[j - 1][4], float)
        d = np.array(p) - src
        d[4] = (d[4] + pi) % (2 * pi) - pi
        u = smooth(a, b, t)
        point = src + u * d
        if h:
            # Lift before lateral travel; settle only once over the landing site.
            k = smooth(a + 0.18 * (b - a), b - 0.18 * (b - a), t)
            point[:2] = src[:2] + d[:2] * k
            point[2] += h * sin(pi * u)
            point[0] += sway * sin(pi * k)
        if self.plan["version"] >= 2 and zone != "wall":
            # Keep concealed draws face down until they are oriented toward the owner.
            if h and zone == "hand" and src[3] > 1.5:
                point[4] = src[4] + d[4] * smooth(0, 0.55, u)
                point[3] = src[3] + d[3] * smooth(0.58, 1, u)
            scale = 38 / 42 if self.cfg["style"] == "ocean" else 1
            point[2] = max(
                point[2],
                scale * (abs(sin(point[3])) * 1.11 + abs(cos(point[3])) * 2.10),
            )
        return s, ("flight" if h else zone), point

    def grip(self, s, side, t):
        best = None
        for seat, h, i, a, b in self.holds:
            if seat != s or side != h or t < a - 0.46 or t > b + 0.46:
                continue
            u = smooth(a - 0.46, a - 0.09, t) * (1 - smooth(b + 0.09, b + 0.46, t))
            g = smooth(a - 0.15, a, t) * (1 - smooth(b, b + 0.15, t))
            p = self.state(i, max(a, min(b, t)))[2]
            p[2] += 6 * (1 - smooth(a - 0.28, a, t) + smooth(b, b + 0.28, t))
            if best is None:
                best = (p, u, g, False)
            else:
                q, v, old, _ = best
                best = (
                    (p * u + q * v) / max(1e-9, u + v),
                    min(1, u + v),
                    max(g, old),
                    False,
                )
        return best

    def view(self, t):
        j = max(0, bisect_right(self.times, t) - 1)
        a = self.times[j]
        x = np.array(self.look[j][1:])
        if j:
            end = min(self.times[j + 1] if j + 1 < len(self.times) else a + 1, a + 0.88)
            x = x + (np.array(self.look[j - 1][1:]) - x) * (1 - smooth(a, end, t))
        # Optional fixture poses affect both image and label cameras. Keep
        # the recorded deal, actions and every physical trajectory intact.
        for start, stop, pitch, yaw in self.plan.get("glances", ()):
            if start < t < stop:
                weight = smooth(start, start + 0.85, t) * smooth(-stop, -stop + 0.85, -t)
                x[3:5] += (np.array([pitch, yaw]) - x[3:5]) * weight
        q = self.phase
        x += np.array(
            [
                0.16 * sin(5 * t + q),
                0.19 * sin(2 * t),
                0.16 * cos(3 * t),
                0.43 * sin(2.8 * t + q) + 0.1 * sin(17 * t),
                0.45 * sin(3 * t) + 0.1 * sin(13 * t + q),
                0.13 * cos(4 * t + q),
            ]
        )
        return x
