# v20_metrics.py
"""明局麻将 V20 独立评测：快照审计与按座位牌种真值比对（仅标准库）。"""

import math
from collections import Counter

SNAP_KEYS = frozenset(
    ("frame", "t_ms", "segment", "items", "ambiguous", "hypotheses", "plane")
)
ITEM_KEYS, TRUTH_KEYS = (
    frozenset(("id", "seat", "zone", "code", "frame", "ms")),
    frozenset(("seat", "zone", "code")),
)
ZONES, SEATS, PROB_KEYS = (
    frozenset(("hand", "river", "meld")),
    frozenset(range(4)),
    ("prob", "p", "probability", "weight"),
)
CODES = frozenset(f"{s}{n}" for s in "WBT" for n in "123456789")


def _req(cond, msg):
    if not cond:
        raise ValueError(msg)


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _non_finite(obj):  # 递归统计嵌套结构中的 NaN/Inf
    if _is_num(obj):
        return int(not math.isfinite(obj))
    if isinstance(obj, dict):
        return sum(_non_finite(v) for v in obj.values())
    return sum(_non_finite(x) for x in obj) if isinstance(obj, (list, tuple)) else 0


def _check_item(it, full):  # 校验单条牌面；真值允许无 id/frame/ms
    _req(
        isinstance(it, dict) and (ITEM_KEYS if full else TRUTH_KEYS).issubset(it),
        "item 字段非法",
    )
    seat, zone, code = it["seat"], it["zone"], it["code"]
    _req(
        _is_int(seat)
        and seat in SEATS
        and isinstance(zone, str)
        and zone in ZONES
        and (zone != "hand" or seat == 0),
        "seat/zone 非法",
    )
    _req(isinstance(code, str) and code in CODES, "code 仅允许 W/B/T+1..9")
    if full:
        iid, ifr, ims = it["id"], it["frame"], it["ms"]
        _req(
            ((isinstance(iid, str) and bool(iid.strip())) or _is_int(iid))
            and _is_int(ifr)
            and ifr >= 0
            and _is_num(ims)
            and (not math.isfinite(ims) or ims >= 0),
            "item id/时间非法",
        )


def _check_snap(s, offline=None):  # 校验单帧快照结构与类型，拒绝非法输入
    _req(isinstance(s, dict) and SNAP_KEYS.issubset(s), "snapshot 字段非法")
    _req(
        ("offline" not in s or isinstance(s["offline"], bool))
        and (
            offline is not False
            or (s.get("offline") is not True and s.get("mode") != "offline")
        ),
        "离线快照必须以 offline=True 审计",
    )
    if offline is True:
        _req(s.get("offline") is True, "事后审计要求明确的离线标记")
    fr, t_ms, seg, items, amb = (
        s["frame"],
        s["t_ms"],
        s["segment"],
        s["items"],
        s["ambiguous"],
    )
    _req(
        _is_int(fr)
        and fr >= 0
        and _is_num(t_ms)
        and (not math.isfinite(t_ms) or t_ms >= 0),
        "snapshot frame/t_ms 非法",
    )
    _req(
        (_is_int(seg) and seg >= 0) or (isinstance(seg, str) and bool(seg.strip())),
        "snapshot segment 非法",
    )
    _req(
        isinstance(items, list)
        and (isinstance(amb, (list, dict, bool)) or (_is_int(amb) and amb >= 0))
        and isinstance(s["hypotheses"], (list, dict))
        and (s["plane"] is None or isinstance(s["plane"], (dict, list))),
        "snapshot 容器字段非法",
    )
    for it in items:
        _check_item(it, True)


def _check_hyps(group):  # 校验概率分支：有限、[0,1]、归一化，返回 (分支数, 异常数)
    if not group:
        return 0, 0
    if isinstance(group, dict):
        vals = list(group.values())
        if all(_is_num(v) for v in vals) or all(
            isinstance(v, dict) and any(k in v for k in PROB_KEYS) for v in vals
        ):
            return _check_hyps(vals)
        if all(isinstance(v, (list, dict)) for v in vals):
            res = [_check_hyps(v) for v in vals]
            return max(b for b, _ in res), sum(e + int(b == 0) for b, e in res)
        return len(vals), 1
    ps = [
        h
        if _is_num(h)
        else (
            next((h[k] for k in PROB_KEYS if k in h), None)
            if isinstance(h, dict)
            else None
        )
        for h in group
    ]
    ok_ps = [
        float(p) for p in ps if _is_num(p) and math.isfinite(p) and 0.0 <= p <= 1.0
    ]
    err = len(ps) - len(ok_ps)
    return len(ps), err + int(not err and abs(sum(ok_ps) - 1.0) > 1e-3)


def audit(
    snapshots, offline=False
):  # 审计前缀时间/切段/重复身份/牌种超量/有限数/概率分支
    _req(
        isinstance(offline, bool) and isinstance(snapshots, list),
        "offline 必须为布尔且 snapshots 必须为列表",
    )
    max_fr = max_t = prev_seg = None
    seen_segs, c = set(), Counter()
    for s in snapshots:
        _check_snap(s, offline)
        fr, t_ms, seg, items = s["frame"], s["t_ms"], s["segment"], s["items"]
        _req(prev_seg is None or type(seg) is type(prev_seg), "segment 类型不一致")
        c["nf"] += _non_finite(s)
        t_ok = math.isfinite(t_ms)
        c["pref"] += int(
            (max_fr is not None and fr <= max_fr)
            or not t_ok
            or (max_t is not None and t_ms < max_t)
        )
        max_fr, max_t = (
            (fr if max_fr is None else max(max_fr, fr)),
            (max_t if not t_ok else (t_ms if max_t is None else max(max_t, t_ms))),
        )
        if prev_seg is not None and seg != prev_seg:
            c["seg_chg"] += 1
            c["seg"] += int(
                seg in seen_segs or (isinstance(seg, int) and seg < prev_seg)
            )
        seen_segs.add(seg)
        prev_seg = seg
        c["pref"] += sum(
            it["frame"] > fr
            or not math.isfinite(it["ms"])
            or (t_ok and it["ms"] > t_ms)
            for it in items
        )
        c["dup"] += len(items) - len({it["id"] for it in items})
        c["over"] += sum(v > 4 for v in Counter(it["code"] for it in items).values())
        br, pe = _check_hyps(s["hypotheses"])
        amb = bool(s["ambiguous"])
        c["prob"] += pe + int(amb and br == 0)
        c["amb_f"], c["hyp_f"], c["max_br"], c["plane_f"] = (
            c["amb_f"] + amb,
            c["hyp_f"] + (br > 0),
            max(c["max_br"], br),
            c["plane_f"]
            + int(
                isinstance(s["plane"], dict)
                and bool(s["plane"].get("valid"))
                and s["plane"].get("inlier_count", 0) >= 3
            ),
        )
    return {
        "offline": offline,
        "mode": "offline" if offline else "online",
        "ok": not any(c[k] for k in ("pref", "seg", "dup", "over", "nf", "prob")),
        "frames": len(snapshots),
        "segments": len(seen_segs),
        "segment_changes": c["seg_chg"],
        "prefix_time_errors": c["pref"],
        "segment_errors": c["seg"],
        "duplicate_id_errors": c["dup"],
        "tile_over_limit_errors": c["over"],
        "non_finite_errors": c["nf"],
        "prob_branch_errors": c["prob"],
        "ambiguous_frames": c["amb_f"],
        "hypothesis_frames": c["hyp_f"],
        "max_branches": c["max_br"],
        "plane_frames": c["plane_f"],
    }


def compare(
    snapshots, truth
):  # 仅评测端访问真值：按座位牌种统计完整局面/手牌/牌河/副露正确数
    _req(
        isinstance(snapshots, list)
        and isinstance(truth, list)
        and len(snapshots) == len(truth),
        "snapshots 与 truth 必须为等长列表",
    )
    full_ok = hand_ok = river_ok = meld_ok = 0
    for s, tr in zip(snapshots, truth):
        _check_snap(s)
        _req(isinstance(tr, list), "truth 每帧必须为 items 列表")
        for it in tr:
            _check_item(it, False)
        _req(
            all(v <= 4 for v in Counter(it["code"] for it in tr).values()),
            "真值同种牌不得超过 4 张",
        )
        pb = {
            z: Counter((it["seat"], it["code"]) for it in s["items"] if it["zone"] == z)
            for z in ZONES
        }
        tb = {
            z: Counter((it["seat"], it["code"]) for it in tr if it["zone"] == z)
            for z in ZONES
        }
        h, r, m = (
            pb["hand"] == tb["hand"],
            pb["river"] == tb["river"],
            pb["meld"] == tb["meld"],
        )
        hand_ok, river_ok, meld_ok, full_ok = (
            hand_ok + h,
            river_ok + r,
            meld_ok + m,
            full_ok + (h and r and m),
        )
    n = len(snapshots)
    return {
        "frames": n,
        "full_correct": full_ok,
        "hand_correct": hand_ok,
        "river_correct": river_ok,
        "meld_correct": meld_ok,
        "full_acc": full_ok / n if n else 0.0,
        "hand_acc": hand_ok / n if n else 0.0,
        "river_acc": river_ok / n if n else 0.0,
        "meld_acc": meld_ok / n if n else 0.0,
    }
