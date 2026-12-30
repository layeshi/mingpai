"""Necessary conditions on public observations. No simulation or guess at unseen tiles.

Coordinates are viewer-relative, clockwise as in turn_order.js. A pass only
means that this local constraint is satisfied. It cannot close a history gap.
"""

from collections import Counter
from typing import NamedTuple

FACES = frozenset(f"{s}{n}" for s in "WBT" for n in range(1, 10))
SEATS = (0, 1, 2, 3)
RULES = ("cs-v1", "sc-v1")


class Verdict(NamedTuple):
    status: str
    reason: str


def passed(reason):
    return Verdict("pass", reason)


def conflict(reason):
    return Verdict("conflict", reason)


def unknown(reason):
    return Verdict("unknown", reason)


def meld(rule, seat, codes, missing=None):
    if rule not in RULES or seat is None or not codes or None in codes:
        return unknown("规则、座位或牌面不全")
    if seat not in SEATS or len(codes) not in (3, 4) or not set(codes) <= FACES:
        return conflict("副露格式错误")
    if rule == "sc-v1" and seat == 0 and any(c[0] == missing for c in codes):
        return conflict("本人副露含定缺花色")
    if len(set(codes)) == 1:
        return passed("碰" if len(codes) == 3 else "杠")
    if rule == "sc-v1":
        return conflict("四川不允许吃牌")
    if (
        len(codes) == len(set(codes)) == 3
        and len({c[0] for c in codes}) == 1
        and int(max(codes)[1]) - int(min(codes)[1]) == 2
    ):
        return passed("吃")
    return conflict("不是同色顺子、刻子或杠")


def conservation(codes):
    counts = Counter(codes)
    if None in counts:
        return unknown("存在未读牌")
    if not counts.keys() <= FACES:
        return conflict("牌面超出三门序数牌")
    excess = sorted(c for c, n in counts.items() if n > 4)
    if excess:
        return conflict("同名牌超过四张 " + ",".join(excess))
    return passed("未超过四张")


def validate(rule, missing, hand, rivers, melds):
    """Complete ordinary discard view, matching lesson.cpp (no played tile)."""
    if (
        rule not in RULES
        or missing is None
        or hand is None
        or rivers is None
        or melds is None
    ):
        return unknown("比较输入不完整")
    if missing not in (("W", "B", "T") if rule == "sc-v1" else ("",)):
        return conflict("定缺与规则不符")
    if len(rivers) != 4 or len(melds) != 4 or len(hand) + 3 * len(melds[0]) != 14:
        return conflict("座位数或整手张数错误")
    cards = list(hand)
    for seat, (river, groups) in enumerate(zip(rivers, melds)):
        cards.extend(river)
        if len(groups) > 4:
            return conflict("副露超过四组")
        for codes in groups:
            result = meld(rule, seat, codes, missing)
            if result.status != "pass":
                return result
            if seat == 0 and rule == "cs-v1" and len(codes) == 4:
                return unknown("长沙本人杠后锁牌状态未知")
            cards.extend(codes)
    return conservation(cards)


def claim(
    rule,
    river,
    key,
    seat,
    codes,
    *,
    taken=False,
    consumed=(),
    missing=None,
    active=SEATS,
):
    """river maps chronological action keys to (seat, face), not face to seat."""
    check = meld(rule, seat, codes, missing)
    if check.status != "pass":
        return check
    if key in consumed:
        return conflict("来源已经取用")
    if key not in river:
        return unknown("缺少公开来源")
    source, code = river[key]
    if source is None or code is None:
        return unknown("来源未确认")
    if (
        source == seat
        or code not in codes
        or source not in active
        or seat not in active
    ):
        return conflict("来源座位或牌面不符")
    if check.reason == "吃" and (source + 1) % 4 != seat:
        return conflict("只可吃上家弃牌")
    if key != next(reversed(river)):
        return conflict("其后已有弃牌")
    if not taken:
        return unknown("没有取用证据，保留河牌")
    return passed("唯一消费 " + str(key))


def upgrade(prior, seat, codes, source=None):
    # regional::Table::kong(n=1) modifies a pung in place.
    if source is not None:
        return conflict("补杠禁止再次取河牌")
    if prior is None:
        return unknown("没有已确认的碰")
    owner, old = prior
    if (
        owner != seat
        or seat not in SEATS
        or len(old) != 3
        or len(set(old)) != 1
        or old[0] not in FACES
        or list(codes) != [old[0]] * 4
    ):
        return conflict("补杠与碰不符")
    return passed("原碰增加一张")


def rotation(previous, current, active=SEATS):
    if previous is None or current is None or active is None:
        return unknown("轮转起点不全")
    if len(set(active)) < 2 or not set(active) <= set(SEATS):
        return conflict("已终局或在场座位无效")
    if previous not in active or current not in active:
        return conflict("离场后仍有动作")
    expected = next(
        (previous + i) % 4 for i in range(1, 4) if (previous + i) % 4 in active
    )
    if current != expected:
        return unknown(f"顺序有缺口，应轮到座位 {expected}，需排查吃碰杠或离场")
    return passed("在场轮转相符")


def exit_seat(rule, previous, seat, following, active, flipped):
    if rule not in RULES or previous is None or seat is None or following is None:
        return unknown("缺少规则或跳座依据")
    if rule != "sc-v1" or seat not in active or previous == seat or seat == 0:
        return conflict("不允许该离场")
    if not flipped or rotation(previous, seat, active).status != "pass":
        return unknown("没有整排翻面与跳座的联合证据")
    return rotation(previous, following, [s for s in active if s != seat])
