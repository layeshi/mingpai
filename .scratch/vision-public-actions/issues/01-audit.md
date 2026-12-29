# 01　固定逐手差错和逐次吃碰的基线
Status: ready-for-agent

[计划](../../../docs/plans/2026-12-29-v21-vision-optimization.md) · [复核步骤](../../../brain/evidence/vision-public/reproduce.md) · [原计分器](../../../brain/vision/tiles/resume_score.py)

**拟新增**　`brain/vision/tiles/public_audit.py`、`brain/tests/test_public_audit.py`，仅评测端使用。沿用 `replay_score.py` 的弃牌匹配、`evaluate.py` 的框匹配和 `round_metrics.py` 的分区计数。不得让识别器导入评测代码。

1. 先写反例。一条缺口影响多手、两次吃碰对应同一次本人弃牌、同种牌不同实体、换号与断流。事件按录像、连续段、动作编号和起始时点去重，本人机会按牌墙和出牌前帧去重。确认首轮测试因缺少实现而失败。
2. 用 `blind-games.json.gz`、`selection.json` 和 `predictions.json` 校验收据。按本人出牌前末帧的真值核对实际采用的候选帧，分开看当手手牌、视觉记忆中的公开牌和牌谱中的公开牌。没有候选时保留未定位或无候选。若当时真值和末帧不同，单列时点问题。
3. 对每次他家吃碰，以动作结束后的第一个采样点为起点，分别看前 10 个采样点和下次本人弃牌前。记录三张可见、检测、读对、分区、记忆成组、来源生效和后续手数。运行时看不到这些真值窗口。
4. 新增四张交接表。按机位统计超量、原片帧率和牌河检查点。按摸牌、吃、碰拆分无候选，未定位另列。每手记录当时仍未决的全部疑点以及相同疑点涉及的其他手。最后按策略列出当前录像是否有足够信息，严禁把评测标签用于实际补全。核对[本机诊断](../../../brain/evidence/vision-public/reproduce.md)中的原片时间戳、观测编号和两个漏报窗口。
5. 原封存环境用下列命令复核。干净检出的摄影台源码与原冻结环境有差异，先参照[版本说明](../../../brain/evidence/vision-joint/reproduce.md)，不可重写冻结清单。把便于独立复查的计数和合成反例一起归档。

```sh
.venv/bin/python -B -m unittest brain.tests.test_public_audit brain.tests.test_resume_evidence
.venv/bin/python -B brain/vision/tiles/resume_blind.py verify build/v184/new
```

**应复现**　20 盘分 16 常规、4 专项。常规 72 次中合格 26、局面错 19、吻合仍暂停 15、无候选 10、未定位 2，多报 3。19 手分为视觉记忆对而牌谱错 8、两者错法不同 7、两者同错 4。24 次他家吃碰对应 20 次不同本人弃牌。历史常规另列 453 手和 163 次他家吃碰，不与本轮合并。

**交接检查**　常规 16 盘共 9,016 帧，逐帧间隔 200 毫秒。57 次摸后出牌中 7 次无候选、2 次未定位。其余 3 次无候选在碰后 2 次、吃后 1 次。核对时同时保留已定位但手牌不全，以及整手可用却没定位出牌的样例。叠加 [07](07-confirmation.md) 前先冻结原始输出，确保人工更正无法影响纯自动结果。

## Comments

2026-12-29　已用原始收据复算全部 20 盘及 130 盘历史观测。补充取证与报出时点、两路公开牌差异、首个疑点和后续影响，见 [逐手证据](../../../brain/evidence/vision-public/diagnostics.json.gz)。
