"""Compile legal table transitions into persistent, time-indexed physical tile tracks."""

import math, os, sys, json, random, secrets
from pathlib import Path
from hashlib import sha256
from collections import Counter
from math import pi, sin, cos

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "brain/arena"))
from live_table import CODES, judge, wall, present
from external.exam import validate_sources


def binary(version="cs-v1"):
    if version not in ("cs-v1", "sc-v1"):
        raise ValueError("视觉基准仅支持 cs-v1 和 sc-v1")
    for d in ("virtual/judge", "b13", "brain", "b14", "arena-live"):
        p = ROOT / "build" / d / "region_exam"
        if p.is_file():
            return p
    raise ValueError("先按说明构建 region_exam")


def new_seed():
    return secrets.randbelow(2**31)


def simulate(rule, seed, source=None):
    if rule not in ("cs", "sc"):
        raise ValueError("玩法无效")
    if source is not None:
        validate_sources([source])
        if rule != source["rule"]:
            raise ValueError("请选择牌谱对应玩法")
        if any(
            any(len(a) > 64 or not a.isascii() or not a.isprintable() for a in row)
            for row in source["moves"]
        ):
            raise ValueError("牌谱动作无效")
    cards = source["wall"] if source else wall(seed)
    engine = binary()
    moves = []
    board = present(None, judge(engine, rule, cards, []))
    boards = [board]
    while not board["done"]:
        i = len(moves)
        if i >= 350 or source and i >= len(source["moves"]):
            raise ValueError("牌谱未结束或过长")
        commands = source["moves"][i] if source else ["@B11"] * 4
        step = judge(engine, rule, cards, moves, commands)
        moves.append([d[0] for d in step["decisions"]])
        board = present(board, step)
        boards.append(board)
    if source and (
        moves != source["moves"]
        or board["scores"] != source["scores"]
        or board["ledger"] != source["ledger"]
    ):
        raise ValueError("牌谱与裁判的动作或结算不一致")
    record = source or dict(
        rule=rule,
        version=rule + "-v1",
        origin="mingju-local",
        kind="simulation",
        authorized=True,
        split="development",
        id=sha256(bytes(cards)).hexdigest()[:16],
        wall=cards,
        moves=moves,
        scores=board["scores"],
        ledger=board["ledger"],
    )
    return record, boards


def options(user):
    out = {}
    for k in ("seed", "motion", "camera", "visual"):
        v = user.get(k)
        if v in (None, ""):
            v = new_seed()
        if type(v) != int or not 0 <= v < 2**31:
            raise ValueError("种子须为 0 到 2147483647 的整数")
        out[k] = v
    for k, values in dict(
        rule=["cs", "sc"],
        seat=[0, 1, 2, 3],
        room=["club", "home"],
        light=["day", "warm", "glare"],
        style=["jade", "ocean"],
        layout=["natural", "tidy", "crowded"],
    ).items():
        v = user.get(k, values[0])
        if v == "random":
            v = random.Random(str(out["visual"]) + k).choice(values)
        if v not in values:
            raise ValueError(f"配置无效 {k}")
        out[k] = v
    cast = user.get("cast") or random.Random(out["visual"]).sample(range(6), 4)
    if (
        not isinstance(cast, list)
        or len(cast) != 4
        or any(type(i) != int or i not in range(6) for i in cast)
        or len(set(cast)) < 4
    ):
        raise ValueError("须选 4 名不同人物")
    out["cast"] = cast
    return out


def position(side, x, y, z, flip=0, turn=0):
    a = side * pi / 2
    return [
        round(x * cos(a) - y * sin(a), 5),
        round(y * cos(a) + x * sin(a), 5),
        z,
        flip,
        a + turn,
    ]


class Table:
    def __init__(self, cfg, game):
        self.cfg = cfg
        self.cards = game["wall"]
        self.r = random.Random(cfg["motion"])
        self.lay = random.Random(f"layout-{cfg['motion']}")
        self.t = 0
        self.scale = 1 if cfg["style"] == "jade" else 38 / 42
        self.z = 1.11 * self.scale
        self.tracks = [[] for _ in range(108)]
        self.events = []
        self.holds = []
        self.hand = [[] for _ in range(4)]
        self.river = [[] for _ in range(4)]
        self.packs = [[] for _ in range(4)]
        self.open = set()
        self.offered = None
        self.last = None
        self.front = 52
        self.tail = 105 if cfg["rule"] == "cs" else 107
        self.cells = [
            (x * 5.28, y * 5.28)
            for x in (-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5)
            for y in (-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5)
            if x * x + y * y > 2
        ]
        self.used = {}
        self.tempo = [self.r.uniform(0.87, 1.14) for _ in range(4)]
        self.handpref = [self.r.choice([1, -1, -1, -1]) for _ in range(4)]
        self.opening()

    def view(self, s):
        return (s - self.cfg["seat"]) % 4

    def place(self, i, s, zone, p, a, b, arc=0, drift=0):
        row = self.tracks[i]
        if row and row[-1][2:5] == [s, zone, p]:
            return
        if row and row[-1][1] > a + 0.00001:
            raise ValueError((i, row[-1], a))
        row.append(
            [round(a, 5), round(b, 5), s, zone, p, round(arc, 4), round(drift, 4)]
        )

    def event(self, s, act, ids, span, **info):
        dur = span * self.r.uniform(0.9, 1.15) * (self.tempo[s] if s >= 0 else 1)
        a = self.t + 0.34
        b = a + dur
        self.events.append(
            dict(
                time=round(a, 5),
                end=round(b, 5),
                seat=s,
                action=act,
                tiles=list(ids),
                **info,
            )
        )
        self.t = b + self.r.uniform(0.30, 0.60)
        return a, b

    def carry(self, i, s, zone, p, a, b, actor=None, grip=True, side=None):
        old = self.tracks[i][-1][4]
        self.place(
            i, s, zone, p, a, b, self.r.uniform(6.8, 10.6), self.r.uniform(-1.8, 1.8)
        )
        if not grip:
            return
        v = self.view(s if actor is None else actor)
        x = (old[0] + p[0]) * cos(v * pi / 2) + (old[1] + p[1]) * sin(v * pi / 2)
        h = side or (-1 if x > 13 else 1 if x < -13 else self.handpref[v])
        self.holds.append([v, h, i, round(a, 5), round(b, 5)])

    def handpos(self, s, j, count):
        m = len(self.packs[s])
        step = 3.14 * self.scale
        x = (j - (count - 1) / 2) * step + min(m * 1.28, 11)
        return position(
            self.view(s),
            x,
            -34.2,
            self.z if s in self.open else 2.1 * self.scale,
            -pi / 2 if s in self.open else 0,
        )

    def arrange(self, s, a, b, skip=()):
        for j, i in enumerate(self.hand[s]):
            if i not in skip:
                self.place(i, s, "hand", self.handpos(s, j, len(self.hand[s])), a, b)

    def opening(self):
        self.events.append(dict(time=0, end=1.05, seat=-1, action="RISE", tiles=[]))
        for i in range(108):
            k = i // 2
            side = next(j for j, bound in enumerate((13, 26, 40, 54)) if k < bound)
            x = (k - [6, 19, 32.5, 46.5][side]) * 3.06 * self.scale
            z = self.z * (3 if i % 2 == 0 else 1)
            p = position(self.view(side), x, -24.85, z, pi / 2)
            self.place(i, -1, "wall", p[:2] + [z - 5.4] + p[3:], 0, 0)
            self.place(i, -1, "wall", p, 0.08, 1.05)
        self.t = 1.14
        for block in (0, 4, 8, 12):
            for s in range(4):
                ids = list(range(13 * s + block, 13 * s + min(block + 4, 13)))
                a, b = self.event(s, "DEAL", ids, 0.56)
                for j, i in enumerate(ids):
                    self.hand[s].append(i)
                    self.carry(
                        i,
                        s,
                        "hand",
                        self.handpos(s, block + j, 13),
                        a,
                        b,
                        grip=j == len(ids) // 2,
                    )
        a, b = self.event(-1, "SORT", [], 1.32)
        for s in range(4):
            self.hand[s].sort(key=self.cards.__getitem__)
            for j, i in enumerate(self.hand[s]):
                self.place(
                    i, s, "hand", self.handpos(s, j, 13), a, b, 2.2 + (j % 4) * 1.8
                )

    def take(self, s, t):
        options = [i for i in self.hand[s] if self.cards[i] == t]
        i = self.r.choice(options)
        self.hand[s].remove(i)
        return i

    def discard(self, s, i):
        base = self.view(s)
        n = len(self.river[s])
        layout = self.cfg["layout"]
        spread = {"natural": 6, "tidy": 0, "crowded": 9}[layout]

        def cost(cell):
            x, y = cell
            a = base * pi / 2
            u = x * cos(a) + y * sin(a)
            v = y * cos(a) - x * sin(a)
            return (
                abs(u - (n % 5 - 2) * 5.28) * 0.65
                + abs(v + 8 + (n // 5) * 5.28)
                + self.lay.uniform(0, spread)
            )

        cell = min(self.cells, key=cost)
        self.cells.remove(cell)
        self.used[i] = cell
        x, y = cell
        jitter = spread * 0.022
        return [
            x + self.lay.uniform(-jitter, jitter),
            y + self.lay.uniform(-jitter, jitter),
            self.z + (0.36 if math.hypot(x, y) < 9.5 else 0),
            -pi / 2,
            base * pi / 2 + self.lay.uniform(-spread, spread) * 0.03,
        ]

    def swap(self, ev):
        batches = []
        for s, act, *_ in ev:
            batches.append([self.take(s, CODES.index(v)) for v in act.split()[1:]])
        ids = sum(batches, [])
        a, b = self.event(-1, "SWAP", ids, 2.84, by_seat=batches)
        mid = (a + b) / 2
        for s, batch in enumerate(batches):
            dst = (s + 1) % 4
            self.hand[dst] += batch
            for j, i in enumerate(batch):
                self.carry(
                    i,
                    s,
                    "swap",
                    position(self.view(s), (j - 1) * 3.2, -14, self.z, pi / 2),
                    a,
                    mid - 0.23,
                    grip=j == 1,
                )
                self.carry(
                    i,
                    dst,
                    "hand",
                    self.handpos(dst, 10 + j, 13),
                    mid + 0.23,
                    b,
                    grip=j == 1,
                )
            self.arrange(dst, a, mid, skip=batch)
        a, b = self.event(-1, "SORT", [], 1.1)
        for s in range(4):
            self.hand[s].sort(key=self.cards.__getitem__)
            for j, i in enumerate(self.hand[s]):
                self.place(i, s, "hand", self.handpos(s, j, 13), a, b, 2 + j % 4 * 1.5)

    def meld(self, s, op, t, claim):
        ids = []
        need = [t - 1, t, t + 1] if op == "CHI" else [t] * (3 if op == "PENG" else 4)
        if claim:
            src, i = self.last
            assert self.river[src].pop() == i
            self.cells.append(self.used.pop(i))
            need.remove(self.cards[i])
            ids.append(i)
        ids += [self.take(s, v) for v in need]
        a, b = self.event(
            s,
            op,
            ids,
            len(ids) * 1.12,
            code=CODES[t],
            source=self.last[0] if claim else s,
        )
        for j, i in enumerate(ids):
            q = a + j * (b - a) / len(ids)
            self.add_pack(s, i, q, q + (b - a) / len(ids) - 0.47)
        self.arrange(s, b - 0.42, b)

    def add_pack(self, s, i, a, b):
        index = len(self.packs[s])
        self.packs[s].append(i)
        # Split exposed sets over two ledges, kept clear of the hand.
        p = position(
            self.view(s),
            -29.2 + 3.11 * self.scale * (index % 8),
            -33.2 if index < 8 else -38.6,
            self.z,
            -pi / 2,
        )
        self.carry(i, s, "meld", p, a, b)

    def step(self, prev, board):
        ev = board["events"]
        if ev[0][1].startswith("SWAP"):
            self.swap(ev)
            return
        tail = False
        for s, act, *_ in ev:
            op, *args = act.split()
            t = CODES.index(args[0]) if args and args[0] in CODES else None
            if op == "DRAW":
                i = self.tail if tail else self.front
                if tail:
                    self.tail -= 1
                else:
                    self.front += 1
                assert self.cards[i] == t, (act, i, self.cards[i])
                h = self.hand[s]
                h.append(i)
                a, b = self.event(s, op, [i], 1.04, code=CODES[t], tail=tail)
                self.carry(i, s, "hand", self.handpos(s, len(h) - 1, len(h)), a, b)
                self.arrange(s, a, b, skip=[i])
                self.t += self.r.uniform(0.12, 0.67)
            elif op == "PLAY":
                i = self.take(s, t)
                p = self.discard(s, i)
                self.last = (s, i)
                self.river[s].append(i)
                a, b = self.event(s, op, [i], 0.92, code=CODES[t])
                self.carry(i, s, "river", p, a, b)
                self.arrange(s, b, b + 0.23)
            elif op in ("PENG", "CHI", "GANG", "OPEN", "BU"):
                self.meld(s, op, t, prev["phase"] == "PLAY")
                tail = op not in ("PENG", "CHI")
            elif op == "OFFER":
                self.offered = next(i for i in self.hand[s] if self.cards[i] == t)
                self.event(s, op, [self.offered], 0.56, code=CODES[t])
            elif op == "UPGRADE":
                i = self.offered
                self.hand[s].remove(i)
                a, b = self.event(s, op, [i], 1.05, code=CODES[t])
                self.add_pack(s, i, a, b)
                self.arrange(s, b, b + 0.23)
                tail = True
            elif op == "BIRD":
                a, b = self.event(-1, op, [107, 106], 1.45)
                for j, i in enumerate([107, 106]):
                    assert code_at(self.cards, i) == args[j]
                    self.carry(
                        i, -1, "bird", self.discard(0, i), a, b, actor=0, grip=j == 0
                    )
            elif op in ("HU", "SELF", "SHOW"):
                if prev["phase"] == "ROB" and self.offered in self.hand[prev["actor"]]:
                    who = prev["actor"]
                    i = self.offered
                    self.hand[who].remove(i)
                    a, b = self.event(who, "ROB", [i], 0.9, code=CODES[t])
                    self.carry(i, who, "rob", self.discard(who, i), a, b)
                a, b = self.event(
                    s, op, self.hand[s], 0.86, code=args[0] if args else ""
                )
                self.open.add(s)
                self.arrange(s, a, b)
                if op == "SHOW":
                    self.open.remove(s)
                    self.arrange(s, b + 0.15, b + 0.51)
                    self.t += 0.53
            elif op == "LACK":
                self.event(s, op, [], 0.19, code=args[0])
            elif op != "END":
                raise ValueError(act)

    def check(self, b):
        for s in range(4):
            assert sorted(self.cards[i] for i in self.hand[s]) == b["hands"][s]
            assert [self.cards[i] for i in self.river[s]] == b["rivers"][s]
            members = []
            for typ, k in b["packs"][s]:
                members += [k - 1, k, k + 1] if typ == 1 else [k] * (typ + 1)
            assert Counter(self.cards[i] for i in self.packs[s]) == Counter(members)
        assert self.tail - self.front + 1 == b["left"]

    def close(self):
        a, b = self.event(-1, "END", [], 1.25)
        for s in range(4):
            self.open.add(s)
            self.arrange(s, a, b)
        self.t += 1.6
        # Choose the upper physical tile of each stack according to which end is
        # actually drawn first. A replacement draw must not leave a floating tile.
        for i in range(0, 108, 2):
            left, right = self.tracks[i : i + 2]
            if len(right) > 2 and (len(left) == 2 or right[2][0] < left[2][0]):
                left[:2], right[:2] = right[:2], left[:2]


def code_at(cards, i):
    return CODES[cards[i]]


def build_legacy(user, source=None):
    """Record the B11 studio policy explicitly for the versioned vision datasets."""
    plan = build(user, source)
    # Preserve the serialized field order used by the sealed vision plans.
    cfg, record = plan["config"], plan["record"]
    header = {k: cfg[k] for k in ("seed", "motion", "camera", "visual", "rule")}
    policy = "replay" if source is not None else "B11"
    plan["config"] = {**header, "version": record["version"], "policy": policy, **cfg}
    if source is None:
        plan["record"] = {
            "rule": record["rule"],
            "version": record["version"],
            "players": [policy] * 4,
            **record,
        }
    return plan


def build(user, source=None):
    cfg = options(user)
    game, boards = simulate(cfg["rule"], cfg["seed"], source)
    desk = Table(cfg, game)
    desk.check(boards[0])
    for prev, b in zip(boards, boards[1:]):
        desk.step(prev, b)
        desk.check(b)
    desk.close()
    return dict(
        version=2,
        config=cfg,
        record=game,
        duration=round(desk.t, 3),
        events=desk.events,
        tracks=desk.tracks,
        holds=desk.holds,
        steps=len(boards),
    )
