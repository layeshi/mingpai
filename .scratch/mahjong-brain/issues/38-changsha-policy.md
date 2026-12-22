Status: needs-triage

# 38　建立长沙独立基线并接入训练版

P7 · 长沙与四川 · [设计依据](../../../docs/mahjong-brain/04-training.md) · [需求规格](../spec.md) · [任务清单](../../../docs/mahjong-brain/10-tasks.md)

## 前置任务

[24 建立自主训练与候选导出流程](24-training-workflow.md)、[32 交付无需相机的单手练习](32-manual-practice.md)、[33 实现一人对三名 AI 的模拟对局](33-practice-game.md)、[37 实现长沙规则包](37-changsha-engine.md)

## 工作范围

先建立规则型玩家。用合规数据与已批准实验比较从头训练和迁移方案，按需加载当前玩法。

## 验收

分别出具规则和智能兼容记录。无合适模型时只开放已验能力，切回国标不复用长沙缓存。

## 交付物

长沙训练入口、独立对手与验收报告。

## Comments

- 2026-12-22 · 独立策略和共享对照共 160 盘。仅开放规则练习，未认定智能兼容。[开发记录与待验项](../../../brain/evidence/p4-p7/README.md)
