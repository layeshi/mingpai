"""Generate independent, one-step exercises. No production policy or match data."""

import argparse
from collections import Counter
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random
import secrets
from distance import distance

ROOT = Path(__file__).resolve().parents[1]
TARGET = json.loads((ROOT / "fixtures/corpus.json").read_text())["categories"]
T = [s + str(n) for s in "wpb" for n in range(1, 10)] + list("ESWNRGH")
ALL = list(range(34))
RUNS = [[i, i + 1, i + 2] for i in range(27) if i % 9 < 7]
SPLITS = ("development", "validation", "sealed")


def names(cards):
    return [T[t] for t in cards]


def take(h, *tiles):
    result = list(h)
    for t in tiles:
        result.remove(t)
    return result


@lru_cache(80000)
def group(s, eye):
    """One suit, independently remove every possible leftmost meld or head."""
    if not s:
        return not eye
    t = s[0]
    if eye and s.count(t) >= 2 and group(s[2:], False):
        return True
    if s.count(t) >= 3 and group(s[3:], eye):
        return True
    return (
        t < 27
        and t % 9 < 7
        and t + 1 in s
        and t + 2 in s
        and group(tuple(take(s, t, t + 1, t + 2)), eye)
    )


def win(cards):
    parts = [[], [], [], []]
    for t in sorted(cards):
        parts[t // 9].append(t)
    return (
        all(len(s) % 3 != 1 and group(tuple(s), len(s) % 3 == 2) for s in parts)
        and sum(len(s) % 3 == 2 for s in parts) == 1
    )


def ready(r, allowed=ALL, triples=False):
    while True:
        h = [r.choice(allowed)] * 2
        for _ in range(4):
            if triples or r.random() < 0.32:
                h.extend([r.choice(allowed)] * 3)
            else:
                start = r.choice(allowed) // 9
                if start == 3:
                    start = r.randrange(3)
                t = start * 9 + r.randrange(7)
                h.extend([t, t + 1, t + 2])
        if max(Counter(h).values()) <= 4:
            h.pop(r.randrange(14))
            return sorted(h)


def waits(h, known):
    # A draw can only complete a suit of residue 1 or 2, never residue 0.
    sizes = Counter(t // 9 for t in h)
    return {T[t]: 4 - known[t] for t in ALL if sizes[t // 9] % 3 and known[t] < 4 and win(h + [t])}


def pick(values, scale=1):
    maximum = max(values.values())
    return dict(
        best=[a for a, v in values.items() if v == maximum],
        loss={a: maximum - v for a, v in values.items()},
        denominator=scale,
    )


def public(r, h, n, allowed=ALL):
    pool = [t for t in allowed for _ in range(4 - h.count(t))]
    return sorted(r.sample(pool, n))


def sc_value(h):
    counts = Counter(h)
    seven = all(n % 2 == 0 for n in counts.values())
    pung = sorted(counts.values()) == [2, 3, 3, 3, 3]
    if not seven and not win(h):
        return 0
    pure = len({t // 9 for t in h}) == 1
    return (4 if pure else 1) * (2 if seven or pung else 1)


def make(r, cat):
    basic = "basic-v1"
    if cat == "rules":
        h = ready(r)
        t = r.choice(list(waits(h, Counter(h)))) if r.randrange(2) else T[r.choice(public(r, h, 1))]
        cards = sorted(h + [T.index(t)])
        return (
            basic,
            "能否按四组一对和牌？",
            dict(hand=names(cards)),
            dict(win=win(cards)),
            "按花色拆解顺子、刻子和唯一将牌",
        )
    if cat == "efficiency":
        h = ready(r) if r.randrange(2) else sorted(r.sample(ALL * 4, 13))
        seen = public(r, h, r.randrange(1, 41))
        known = Counter(h + seen)
        cards = names(h)
        d = distance(cards)
        outs = {
            t: 4 - known[i] for i, t in enumerate(T) if known[i] < 4 and distance(cards + [t]) < d
        }
        return (
            basic,
            "给出结构向听及仍未见的有效进张",
            dict(hand=cards, visible=names(seen)),
            dict(shanten=d, outs=outs, total=sum(outs.values())),
            "按花色动态规划计算最少补张，枚举来牌并扣除已知张",
        )
    if cat == "observation":
        h = ready(r)
        t = r.choice(public(r, h, 1))
        other = r.choice([x for x in ALL if x != t and h.count(x) < 4])
        seat = r.randrange(4)
        a = [1, seat, T[t]]
        case = r.randrange(6)
        events = [
            [a] * 10,
            [a, [1, seat, T[other]]],
            [a, [2, (seat + 1) % 4, T[t]]],
            [a, [3, seat, T[other]]],
            [a, [2, seat, "?"]],
            [[i + 1, seat, T[t]] for i in range(5 - h.count(t))],
        ][case]
        status = ["deduplicate", "conflict", "accept", "gap", "unknown", "fifth"][case]
        if case == 2 and h.count(t) > 2:
            status = "fifth"
        unseen = (
            4 - h.count(t) - (1 if case == 0 else 2)
            if status in ("deduplicate", "accept")
            else None
        )
        return (
            basic,
            "按事件号合并，能否更新牌局？若能，首条事件的牌还有几张未见？",
            dict(hand=names(h), events=events),
            dict(
                action=status,
                unseen=unseen,
                confirm=status not in ("deduplicate", "accept"),
                new=1 if case == 0 else 2 if status == "accept" else None,
            ),
            "每条为编号、座位、牌。冲突、漏号、未知、第五张均暂停，整批待核",
        )
    if cat == "claims":
        h = ready(r)
        t = r.choice(h)
        if h.count(t) == 4 or win(h + [t]):
            return
        left = r.choice([True, False])
        seen = public(r, h + [t], r.randrange(0, 20))
        known = Counter(h + [t] + seen)
        values = {"过": sum(waits(h, known).values())}

        def offer(op, rest):
            for d in sorted(set(rest)):
                values[op + " 打" + T[d]] = sum(waits(take(rest, d), known).values())

        if h.count(t) >= 2:
            offer("碰", take(h, t, t))
        if h.count(t) == 3:
            values["杠"] = sum(waits(take(h, t, t, t), known).values())
        if left:
            for run in RUNS:
                if t in run and all(j in h for j in run):
                    offer("吃" + T[run[1]], take(h, *take(run, t)))
        if len(values) == 1:
            return
        return (
            basic,
            "过、吃碰后试弃或明杠补摸，哪项下一摸成和机会最大？",
            dict(hand=names(h), visible=names(seen), offered=T[t], fromLeft=left),
            pick(values, 136 - sum(known.values())),
            (
                "仅上家可吃，吃按中张标记。副露算一组，均从未见池均匀摸一次，无他家响应。损失除以分母"
            ),
        )
    if cat == "high_value":
        missing = r.randrange(3)
        suits = [i for i in range(3) if i != missing]
        allowed = [i for i in range(27) if i // 9 != missing]
        route = r.randrange(3)
        if route == 0:
            pairs = r.sample(allowed, 7)
            h = sorted(pairs + pairs[:-1])
        else:
            start = r.choice(suits) * 9
            h = ready(r, list(range(start, start + 9)) if route == 1 else allowed, route == 2)
        h = sorted(h + public(r, h, 1, allowed))
        if sc_value(h):
            return
        known = Counter(h)
        values = {}
        for d in sorted(set(h)):
            rest = take(h, d)
            values[T[d]] = sum(
                (4 - known[t]) * sc_value(rest + [t]) for t in allowed if known[t] < 4
            )
        if max(values.values()) < 2:
            return
        return (
            "sc-v1",
            "清缺后哪种试弃的下一摸自摸每家期望得分最高？",
            dict(hand=names(h), missing="wpb"[missing]),
            pick(values, 94),
            "四川练习版，108张扣本人14张。清一色乘4，七对或碰碰胡乘2，单次均匀摸牌",
        )
    if cat == "defense":
        h = sorted(r.sample(ALL * 4, 14))
        if win(h):
            return
        danger = {}
        for _ in range(3):
            # Explicit hypothetical ranges only, never opponent hands.
            waits_set = r.sample(sorted(set(h)), r.randint(2, 5))
            danger[" ".join(names(sorted(waits_set)))] = [r.randint(1, 6), r.randint(1, 12)]
        values = {
            T[d]: -sum(w * c for ts, (w, c) in danger.items() if T[d] in ts.split())
            for d in sorted(set(h))
        }
        return (
            basic,
            "只比较本次弃牌的期望损失，哪些牌最安全？",
            dict(hand=names(h), ranges=danger),
            pick(values, sum(w for w, c in danger.values())),
            "互斥听口假设，值为权重、放铳损失。按权重枚举，非真实对手概率",
        )
    h = ready(r)
    h = sorted(h + public(r, h, 1))
    if win(h):
        return
    if cat == "endgame":
        # A small specified unseen pool. Each other player still holds 13.
        pool = public(r, h, 40)
        known = Counter({i: 4 - pool.count(i) for i in ALL})
        context = dict(unseen=names(pool))
    else:
        known = Counter(h)
        context = {}
    outs = {T[d]: sum(waits(take(h, d), known).values()) for d in sorted(set(h))}
    if not max(outs.values()):
        return
    data = dict(hand=names(h), **context)
    if cat == "push_fold":
        target = [t for t, n in outs.items() if n == max(outs.values())]
        attack = {t: n * 6 for t, n in outs.items()}
        cost = r.choice([1, 2, 3, 5, 8])
        guard = {t: 5 * v - (122 * cost if t in target else 0) for t, v in attack.items()}
        if len(target) == len(outs):
            return
        data.update(threat=target, costFifths=cost)
        return (
            basic,
            "比较威胁出现前后的最优弃牌",
            data,
            dict(before=pick(attack, 122), after=pick(guard, 610)),
            (
                "下一摸从未见池均匀取一张，成和得6。出现威胁后打出任一标记牌加计 costFifths/5 分风险成本，其他成本为零"
            ),
        )
    if cat == "endgame":
        return (
            basic,
            "只剩最后一次自摸，哪张弃牌和牌机会最大？",
            data,
            pick(outs, 40),
            ("四家门清，另三家暗手39张与最后一摸共40张，按未见池均匀抽一张，忽略接和"),
        )
    return (
        basic,
        "逐种试弃，哪项下一摸和牌机会最大？",
        data,
        pick(outs, 122),
        ("按四组一对分解，穷举每种试弃和未见池的下一摸。损失张数除以122"),
    )


def compact(item):
    return json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def family(data):
    # Same closed starting hand stays out of all other cases, even across tasks.
    return sha256(compact(data["hand"])).hexdigest()


def generate(out, vault):
    out.mkdir(parents=True, exist_ok=False)
    vault.mkdir(parents=True, exist_ok=False, mode=0o700)
    used = set()
    summary = dict(counts={}, files={}, duplicates=0, method="exact-1", total=0)
    for split in SPLITS:
        root = vault if split == "sealed" else out / split
        root.mkdir(exist_ok=True)
        seed = (
            secrets.randbits(128)
            if split == "sealed"
            else (93612 if split == "development" else 18425)
        )
        if split == "sealed":
            (root / "seed").write_text(str(seed))
        r = random.Random(seed)
        for cat, target in TARGET.items():
            size = target * (6 if split == "development" else 2) // 10
            batch = []
            while len(batch) < size:
                record = make(r, cat)
                if not record:
                    continue
                rule, question, data, answer, ref = record
                fam = family(data)
                if fam in used:
                    summary["duplicates"] += 1
                    continue
                used.add(fam)
                code = f"{cat}-{split}-{len(batch):05}"
                item = dict(
                    id=code,
                    category=cat,
                    split=split,
                    source="synthetic-exact-v1",
                    family=fam,
                    game=code,
                    wall=None,
                    parent=None,
                    usage="independent-exercise",
                    file=f"{split}/{cat}.jsonl.gz",
                    rule=rule,
                    question=question,
                    input=data,
                    answer=answer,
                    reference=ref,
                    error=0,
                )
                batch.append(compact(item) + b"\n")
            raw = gzip.compress(b"".join(batch), compresslevel=6, mtime=0)
            (root / (cat + ".jsonl.gz")).write_bytes(raw)
            summary["files"][item["file"]] = sha256(raw).hexdigest()
            summary["counts"].setdefault(cat, {})[split] = size
            summary["total"] += size
            print(split, cat, size, flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("vault", type=Path)
    opts = p.parse_args()
    generate(opts.out, opts.vault)
