# 05　通过旧盘回归后，再做本地独立检查
Status: ready-for-agent

[优化计划](../../../docs/plans/2026-12-29-v18.4-vision-optimization.md) · [上轮预登记](../../vision-continuity/revision.md) · [上轮封存方法](../../../brain/vision/tiles/continuity_blind.py)

**先验证计分器。** 在 `brain/tests/test_resume_evidence.py` 加入漏报、额外报出、超时、错牌和重复牌墙的反例。一个暂停动作影响多手时，动作只算一次，真实弃牌每手各计一次。无论是否定位，所有真实本人弃牌都进入分母。另列多报及其中发出的比较。

1. 按 [01](01-audit.md) 复现 130 盘。对 [02](02-origin.md)、[03](03-order.md)、[04](04-hand.md) 分别保留关闭该项的版本，逐手核对新增和失去。用任意未来片段替换原后缀，之前已成立的证据和已确定的输入必须不变。只在动作已获得证据时向后重算。
2. 建议先通过旧盘安全和跨盘收益检查，再在 `.scratch/vision-resume/validation.md` 预登记版本、样本数、选样范围、起始种子、机位、判定条件与停止条件。沿用 V18.3 的 266 副历史牌墙清单，再加入修订轮 19 副，实施时核对之后新增样本。整墙去重，同墙换视角不算新盘。
3. 建议常规 2 批各 8 盘，每批长沙 cs-v1、四川 sc-v1 各四座。专项另 4 盘，覆盖碰牌来源短暂出现、分帧副露、第四张分区不明、离场后长间隔。以摄影台动作和可见性设计场景，报告实际触发数。某项未触发即记未验证，禁止根据识别成绩重选。
4. 拟新增 `brain/vision/tiles/resume_rounds.py`、`resume_blind.py`，分别运行选样和封存。锁定 V18.3 第 3 版、候选、B10 和摄影台配置。沿用 B11、1024×576、每秒 5 帧，在 Mac 本机渲染。两版使用相同匿名 MP4。只改牌谱时可共享相同视觉观测。一旦改动检测或手牌记忆，分别封存对应的独立输出。
5. 全部录像、观测、牌谱、规则和定缺分支封存后才开分。按批次、玩法、四川离场人数和专项单列。保留输入错误或过晚、未暂停的公开牌错误、过期建议、每盘零比较和完整覆盖情况。展示增加和失去的逐手清单，按盘移除净增益最大的一盘复算。
6. 按[计划的验收条件](../../../docs/plans/2026-12-29-v18.4-vision-optimization.md)判断。若已有开发收益再次未转化为独立收益，停止这一轮规则扩展，先分析未触发和错误的机位分布，再决定是否调整取景或单独训练识别器。

**验证命令**

```sh
.venv/bin/python -B -m unittest brain.tests.test_continuity_evidence brain.tests.test_resume_evidence
node --test brain/tests/{practice,replay,turn_order,continuity,resume}_test.cjs
```

上述候选文件均为后续实施项。实际测试先核对原始分母，再核对变更后的逐盘、逐手和汇总。未登记前不启动新批次。
