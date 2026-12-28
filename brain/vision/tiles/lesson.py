"""One decision prefix to the shared C++ policy. No video, actions or wall."""

import re
import subprocess
from pathlib import Path

BINARY = Path(__file__).resolve().parents[3] / "build/v18/core/mingju_review"


def require(condition, message="请核对手牌、牌河和副露"):
    if not condition:
        raise ValueError(message)


def cards(seq, sizes):
    require(isinstance(seq, list) and len(seq) in sizes)
    require(all(isinstance(c, str) and re.fullmatch("[WBT][1-9]", c) for c in seq))
    return "".join(seq)


def compare(view):
    require(
        isinstance(view, dict)
        and set(view) == {"rule", "missing", "hand", "rivers", "melds"}
    )
    rule, missing = view["rule"], view["missing"]
    require(rule in ("cs-v1", "cs-v2", "sc-v1"), "请选择录像使用的规则版本")
    require(
        missing in ("W", "B", "T") if rule == "sc-v1" else missing == "",
        "请核对本人定缺",
    )
    fields = [
        rule,
        str("WBT".index(missing) if missing else -1),
        "H0" + cards(view["hand"], (2, 5, 8, 11, 14)),
    ]
    for key in ("rivers", "melds"):
        require(isinstance(view[key], list) and len(view[key]) == 4)
    for s, river in enumerate(view["rivers"]):
        values = cards(river, range(109))
        if values:
            fields.append(f"R{s}" + values)
    for s, groups in enumerate(view["melds"]):
        require(isinstance(groups, list) and len(groups) <= 4)
        for group in groups:
            if (
                s == 0
                and rule != "sc-v1"
                and isinstance(group, list)
                and len(group) == 4
            ):
                raise ValueError("长沙开杠后可能锁牌，暂停比较")
            fields.append(f"M{s}" + cards(group, (3, 4)))
    try:
        proc = subprocess.run(
            [BINARY],
            input=" ".join(fields) + "\n",
            timeout=3,
            check=False,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("麻将大脑未就绪，请重新打开 V18 启动程序") from exc
    require(
        proc.returncode == 0, "牌张数量或组合与规则不符，请核对定缺、吃碰杠和同种牌总数"
    )
    best, *rows = proc.stdout.splitlines()
    choices = []
    for row in rows:
        code, distance, *draws = row.split()
        choices.append(
            dict(
                code=code,
                distance=int(distance),
                draws={t: int(n) for t, n in zip(draws[::2], draws[1::2], strict=True)},
            )
        )
    require(best in {c["code"] for c in choices})
    return dict(best=best, choices=choices, policy="B10", rule=rule)
