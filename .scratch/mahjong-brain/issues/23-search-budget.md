Status: needs-triage

# 23　比较快速评价、有限搜索和概率模拟

P4 · 模型复现与增强验证 · [设计依据](../../../docs/mahjong-brain/03-decisions.md) · [需求规格](../spec.md) · [任务清单](../../../docs/mahjong-brain/10-tasks.md)

## 前置任务

[21 比较国标单模型、集成与 B2](21-mcr-baseline.md)、[22 验证对手行为、风险和损失估计](22-opponent-analysis.md)

## 工作范围

用同预算比较 A、B、C，模拟玩家遵守各自可见范围，计算可取消并保留已完成结果。

## 验收

测试模拟中断、候选接近、攻守冲突和无可信结果。输出每类增益与代价，未证明收益的增强不默认启用。

## 交付物

对照配置、搜索轨迹与消融报告。

## Comments
