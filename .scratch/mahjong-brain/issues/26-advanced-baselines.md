Status: needs-triage

# 26　建立 B3、B4 独立策略及 B6 历史快照

P4 · 模型复现与增强验证 · [设计依据](../../../docs/mahjong-brain/05-arena.md) · [需求规格](../spec.md) · [任务清单](../../../docs/mahjong-brain/10-tasks.md)

## 前置任务

[14 建立 B0、B1、B2 固定对手](14-base-opponents.md)、[22 验证对手行为、风险和损失估计](22-opponent-analysis.md)、[23 比较快速评价、有限搜索和概率模拟](23-search-budget.md)

## 工作范围

分别固定多步进攻、攻守兼顾的基线与版本参数，添加混合对手阵容。B6 来自经独立验收的历史最佳，未产生时留空。

## 验收

对手可在同样预算下单独回放，安排未参与调优的留出对手。B6 不能用待测候选填充。

## 交付物

基准对手清单、混合阵容及快照恢复样例。

## Comments

- 2026-12-22 · 已固定 B3/B4，混合阵容与留出对手见清单，B6 待独立验收。[开发记录与待验项](../../../brain/evidence/p4-p7/README.md)
