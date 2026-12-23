Status: needs-triage

# 04　建立逐步盲测与首处分歧回放

[任务索引](../spec.md) · [执行计划](../../../docs/plans/2026-12-23-brain-external-evaluation.md)

## 前置任务

01。地方来源分别依赖 02 或 03 的样本核验

## 工作范围

在 brain/lab/blind_replay.cpp 中使用 brain/include/regional.hpp 的 Table::view 生成玩家视角，先记录预测再读取原响应，用 Table::advance 按原局推进。以 brain/CMakeLists.txt 注册测试，记录原始动作、候选、决策原因和是否兜底。

## 验收

两种玩法各用一盘可重放记录检查逐步选择、首次分歧和终局账本，另测隐牌扰动、错步、强制过牌和缺失响应。长沙补测起手胡、补张、开杠和扎鸟，四川补测换三张、定缺、一炮多响、离场和查叫。缺少外部牌谱时可用本地样例验证程序，外部盲测列为未测。

## 交付物

可重跑命令、逐步明细与分组摘要。以新脚本重建抽样清单，不依赖 build 内临时文件。

## Comments

- 2026-12-23 · 两玩法均可用明局格式完整牌谱逐手盲测，支持首次分歧接管。缺墙和缺响应拒绝，未测真人样本。[结果与复现](../../../brain/evidence/external/README.md)
