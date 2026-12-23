Status: needs-triage

# 07　在算法竞技场复核测试结果

[任务索引](../spec.md) · [执行计划](../../../docs/plans/2026-12-23-brain-external-evaluation.md)

## 前置任务

04 有首份结果即可开始，05 和 06 按实际进度接入

## 工作范围

扩展 brain/arena/research.py、brain/arena/web/index.html 和 brain/arena/web/app.js。按玩法、规则和来源筛选，显示实测分母、缺失项与失败原因。复盘默认隐藏暗牌，将模拟分支与原局分开。

## 验收

在 brain/tests/research_ui.cjs 验证从摘要进入首次分歧、切换玩家视角、还原原局、缺余墙禁止重赛、未测显示为空及损坏报告撤销结论。

## 交付物

在 brain/evidence/external/README.md 汇总复现命令与已测范围。每玩法选一盘解释分歧，另列最值得验证的改进及所需证据。

## Comments

- 2026-12-23 · 已接入独立复盘页、明局 JSON 单盘导入、批量报告、摘要校验和窄屏浏览器测试。[结果与复现](../../../brain/evidence/external/README.md)
