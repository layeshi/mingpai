# 03　离线验证不同解释是否改变 B10 结论
Status: ready-for-agent

[任务清单](../spec.md) · [计划](../../../docs/plans/2026-12-30-v22-vision-optimization.md) · [验收](../validation.md)

**依赖**　[01](01-baseline.md)。复用 `brain/vision/tiles/lesson.py`、`lesson.cpp`、`lesson_policy.py`。拟新增 `brain/vision/tiles/decision_sensitivity.py` 和 `brain/tests/test_decision_sensitivity.py`。脚本禁止写回牌谱、取消暂停或向页面发建议。

1. 先跑[单张牌敏感度](../baseline.md)作为函数检查。再用 3690766 验证只移动同一张牌河牌的座位不改变 B10 结果。分别加入“首选一致但进张不同”“遗漏真实分支”“手牌有歧义”“仅有一个合法选择”的反例。
2. 对所有可观察争议触发，不能按事后是否正确挑手。要求已确认本人手牌、规则、定缺和普通弃牌阶段。仅有封闭的候选座位或来源集合，才能穷举。长间隔不能自行假设最多漏两张。手牌不清、动作阶段不定、未知离场、未知锁牌、分支截断或超时，一律记为无法穷尽。
3. 对每种解释检查合法动作集合、推荐牌及每个选择的向听和有效进张牌种、未见张数。先计算全部选择，再由评测端对照实际弃牌。无合法分支不算一致。首选一致与完整输出一致分列。不要构造 B10 没有提供的收益损失。
4. 以下逻辑只作旁路分类。输入为经[公开规则核对](06-decode.md)的全部可能解释。06 未交付时使用手工构造的封闭固定样例，实际录像只做压力测试。

```python
def classify(views, complete, compare):
    if not complete or not views:
        return "无法穷尽"
    try:
        outputs = [compare(v) for v in views]
    except (ValueError, RuntimeError, TimeoutError):
        return "无法穷尽"
    def signature(out):
        return tuple(sorted((x["code"], x["distance"], tuple(sorted(x["draws"].items())))
                            for x in out["choices"]))
    if len({tuple(sorted(x["code"] for x in o["choices"])) for o in outputs}) > 1:
        return "合法动作变化"
    if len({o["best"] for o in outputs}) > 1:
        return "首选变化"
    return "完整输出一致" if len({signature(o) for o in outputs}) == 1 else "仅首选一致"
```

5. 开分后核对真实解释是否在集合中，记录误判一致、漏分支、耗时、与精确合格的交集及独有手数。合法动作或推荐变化的争议优先复核。只在缺失字段已由当时的玩家视角补齐且策略适配后，另行测 B15 或 CS2。

```sh
.venv/bin/python -B -m unittest brain.tests.test_decision_sensitivity brain.tests.test_lesson_policy brain.tests.test_replay_advice
```

**通过**　所有不完整、超时、首选相同但明细不同的反例分类正确。开启或关闭旁路时，自动比较与暂停输出完全相同。有一次误判一致就回查假设覆盖，不发布“可安全放行”的结论。

## Comments

### 2026-12-30　V22.3 修订版执行完成

- 新增 `brain/vision/tiles/decision_sensitivity.py`、`brain/tests/test_decision_sensitivity.py`。逐手候选、真值核验、误差带与复核队列见 `build/v22/03-decision/sensitivity.json` 和 `report.md`。
- 体制 A 按原 V21 常规 16 盘 81 手统计。按时暂停 36 手中，封闭 10 手，另 26 手无法穷尽。含无候选、未定位、迟到共 45 手无法穷尽。Tier 1 为 8 手（3690766 换座 6 手，吃碰来源合并为单一局面 2 手），Tier 2 为 2 手（3520337 第 257、339 帧，最大进张差 1 张），首选变化和合法集合变化均为 0 手。真值覆盖 10/10，完整一致误判 0/8，仅首选一致误判 0/2。潜在独有手数分别为 8 和 2，与严格合格重叠 0 手。
- 体制 B 独立复现 18 × 27，482 个有效输入，287 个全等、188 个仅首选一致、7 个改变首选。14/18 手所有有效扰动首选不变，18/18 手原首选进张均可能变化。
- 按工单命令生成报告，三组 unittest 共 18 项通过。另对 16 盘全部 82 条封存识别记录逐条对照，开启和关闭旁路的 26 条自动比较、56 条暂停输出一致（含多报）。只读诊断，未改牌谱、解除暂停或向页面发建议。严格合格保持 26/81，局部 B10 一致不证明完整动作史可达。
