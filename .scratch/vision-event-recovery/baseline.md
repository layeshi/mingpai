# 规划依据与可重复检查

[任务清单](spec.md) · [V21 常规与专项](../../brain/evidence/vision-public/holdout/README.md) · [历史与开发](../../brain/evidence/vision-public/README.md)

下表按 V21 已开分结果统计。三组常规分母各自固定，不合并估计泛化率。历史观测沿用当时的视觉版本，不能视为 V19 在原片上重新识别。复核时仓库主线为 `1c5dce2`，本机还有独立于本项的未提交改动。

| 样本 | 常规盘数 | 常规合格 | 专项盘数 | 专项合格 | 吻合仍暂停后的下一手合格 | 下手有按时候选时仍有同一疑点 |
|---|---:|---:|---:|---:|---:|---:|
| 原 V21 独立组 | 16 | 26/81 | 4 | 9/20 | 0/16 | 10/10 |
| 原开发组 | 16 | 33/72 | 4 | 17/21 | 0/14 | 12/14 |
| 历史观测 | 96 | 248/453 | 34 | 76/149 | 0/56 | 49/49 |

“吻合仍暂停”是评分后才能知道的类别。86 对来自 35 盘，剔除没有下一手的情况。相同疑点要求连续段、事件编号、帧和原因相同，或间隔起止、期望座位和原因相同。13 对下一手无按时候选，不参与 71/73 的计算。多次暂停可来自同一根因。

## 用仓库归档复核暂停分布

```sh
.venv/bin/python -B - <<'PY'
from collections import Counter
from pathlib import Path
import gzip, json

base = Path("brain/evidence/vision-public")
def keys(a):
    seg = a["segment"]
    return {("pending", seg, *p) for p in a["pending"]} | {
        ("gap", seg, g["start"], g["frame"], g.get("expected"), g["reason"])
        for g in a["gaps"]}

walls = set()
for file, branch, expected in [
    ("holdout/games","candidate",(81,26,16,10,10)),
    ("recent","source",(72,33,14,14,12)),
    ("history","source",(453,248,56,49,49))]:
    with gzip.open(base/(file+".json.gz")) as src:
        games = json.load(src)
    rows, pairs, issues = [], [], Counter()
    for game in games:
        assert game["wall"] not in walls
        walls.add(game["wall"])
        if game["group"] != "regular":
            continue
        turns = [t[branch] for t in game["turns"]]
        rows.extend(turns)
        for i,a in enumerate(turns):
            if a["ok"] or a["status"] != "局面与时点吻合":
                continue
            issues[min(2,len(a["pending"])+len(a["gaps"]))] += 1
            if i+1 < len(turns):
                pairs.append((a,turns[i+1]))
    timely = [(a,b) for a,b in pairs if b["status"] in ("局面与时点吻合","局面不符")]
    result = (len(rows), sum(t["ok"] for t in rows), len(pairs), len(timely),
              sum(bool(keys(a)&keys(b)) for a,b in timely))
    assert result == expected and not any(b["ok"] for _,b in pairs)
    if branch == "candidate":
        assert issues == {0:1,1:5,2:12}
    print(file, result, issues)
assert len(walls) == 170
PY
```

## 先判断 B10 对哪种变化敏感

把已暂停的 18 手作为开分后的诊断对象。对每手固定规则、本人定缺、手牌和副露，逐一往右家牌河增加一种牌各一张。通过 B10 基本输入检查的 482 个变体中，7 个改变首选，分布在 4 手。9 手含长间隔，其中 1 手有首选变化。每手至少一种变体改变原首选的进张牌种或未见张数。这项试验只测函数敏感度，不说明哪种牌实际缺失、谁打了牌或完整历史是否可行。

| 可能改变首选的盘号和出牌前末帧 | 原首选 | 增加公开牌后的例子 |
|---|---|---|
| 3530600 / 581 | 八条 | 加三筒，改为三筒 |
| 3570908 / 228 | 八条 | 加一万，改为一万 |
| 3570908 / 400 | 五万 | 加二万，改为一万 |
| 3620144 / 229 | 九筒 | 加五条，改为四条 |

下段仅供本机复核，依赖已开分的 `build/v21/new` 和 `build/v18/core/mingju_review`。只在评测侧选择原已封存的规则与定缺分支，不向识别器提供标签或未来画面。

```sh
.venv/bin/python -B - <<'PY'
from copy import deepcopy
from pathlib import Path
import sys, gzip, json
sys.path.insert(0,"brain/vision/tiles")
from lesson import compare

root = Path("build/v21/new")
with gzip.open("brain/evidence/vision-public/holdout/games.json.gz") as src:
    games = json.load(src)
records = []
def detail(out,code):
    return next(x for x in out["choices"] if x["code"] == code)
for g in games:
    if g["group"] != "regular":
        continue
    with gzip.open(root/"sealed"/g["clip"]/"candidate.json.gz") as src:
        plays = json.load(src)["plays"]
    events = json.loads((root/g["batch"]/g["clip"]/"plan.json").read_text())["events"]
    lack = next((e["code"] for e in events if e["action"]=="LACK" and e["seat"]==g["viewer"]), "")
    for t in g["turns"]:
        a = t["candidate"]
        if a["ok"] or a["status"]!="局面与时点吻合":
            continue
        raw, = [q["candidates"][lack]["raw"] for q in plays if q["frame"]==a["reported"]
                and q["candidates"][lack].get("frame")==a["source"]]
        view = dict(raw,rule=g["rule"]+"-v1",missing=lack)
        ref = compare(view)
        code = ref["best"]
        valid, changed, details = 0, {}, 0
        for s in "WBT":
            for i in range(1,10):
                v = deepcopy(view)
                tile = s+str(i)
                v["rivers"][1].append(tile)
                try:
                    trial = compare(v)
                except ValueError:
                    continue
                valid += 1
                if trial["best"] != code:
                    changed[tile] = trial["best"]
                details += detail(ref,code)["draws"] != detail(trial,code)["draws"]
        records.append((valid, len(changed), details))
        print(g["seed"], t["frame"], code, valid, changed, details)
assert len(records)==18 and sum(n for n,_,_ in records)==482
assert sum(m for _,m,_ in records)==7 and sum(m>0 for _,m,_ in records)==4
assert all(d>0 for _,_,d in records)
PY
```

## 额外的本机材料

本机 `outputs/识别瓶颈复核-20261230/` 下的 `README.md`、`audit.py`、`probe_seats.py`、`check_replay.py` 和 `prefix.json` 分别记录逐手复核、座位试验和 30 个中间帧。四档最低座位分数为不另设限、0.80、0.90、0.95，试验对最新组的净增分别为 3、4、4、0 手，均未跨盘获益。不能直接采用其中一个阈值。中间帧有 29 帧处于观察中，1 帧手牌已过期，均不在取证或真实出牌前末帧。

`outputs/视频大模型试测-20261229/README.md` 里的本地 Qwen3-VL-8B 量化版整桌与局部均为 0/44 组完整读对副露。另一次会话模型所看的历史与疑难样本分别只有 10 次、6 次真实吃碰，虽判断对出牌和接收座位，但所用素材、输入、工具和交互条件不同，不能当作端侧准确率。以上本机输出均为忽略目录，干净检出没有这些文件。
