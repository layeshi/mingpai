Status: needs-triage

# 13　用外部牌谱重放核验 M1

P2 · 完整国标模拟器 · [设计依据](../../../docs/mahjong-brain/06-evaluation.md) · [需求规格](../spec.md) · [任务清单](../../../docs/mahjong-brain/10-tasks.md)

## 前置任务

[07 建立独立牌理判例和双端回归](07-independent-cases.md)、[08 建立题库目录和数据隔离检查](08-corpus-splits.md)、[12 隔离裁判、四家玩家和随机状态](12-player-isolation.md)

## 工作范围

选用来源明确的国标裁判记录，逐步核对动作、可见信息、抢杠、和牌和结算。已研究材料只作回归。

## 验收

每盘能定位首个分歧并重现。列明数据覆盖、未覆盖与失败，关键错误未消除不得认定 M1。

## 交付物

裁判对比报告和 M1 证据目录。

## Comments
