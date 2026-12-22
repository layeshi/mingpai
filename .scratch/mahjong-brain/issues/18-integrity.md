Status: needs-triage

# 18　建立正式评测完整性检查

P3 · 算法竞技场首期 · [设计依据](../../../docs/mahjong-brain/06-evaluation.md) · [需求规格](../spec.md) · [任务清单](../../../docs/mahjong-brain/10-tasks.md)

## 前置任务

[08 建立题库目录和数据隔离检查](08-corpus-splits.md)、[12 隔离裁判、四家玩家和随机状态](12-player-isolation.md)、[16 实现按牌墙汇总与不确定性报告](16-paired-statistics.md)

## 工作范围

把隐牌扰动、随机源、样本交叉、留出对手、资源限制、异常记录接入统一检查。

## 验收

分别注入泄漏、污染、失配和丢失失败记录，均能阻止有效成绩发布，并列出受影响实验范围。

## 交付物

完整性报告与故障用例。

## Comments
