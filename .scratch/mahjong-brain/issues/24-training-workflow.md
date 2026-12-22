Status: needs-triage

# 24　建立自主训练与候选导出流程

P4 · 模型复现与增强验证 · [设计依据](../../../docs/mahjong-brain/04-training.md) · [需求规格](../spec.md) · [任务清单](../../../docs/mahjong-brain/10-tasks.md)

## 前置任务

[08 建立题库目录和数据隔离检查](08-corpus-splits.md)、[14 建立 B0、B1、B2 固定对手](14-base-opponents.md)

## 工作范围

以小型合成样本验证 PyTorch 监督、蒸馏与导出链路，分开教师和交付模型，预留强化学习试验接口。

## 验收

训练特征无终局答案，版本可追溯，错误的动作编码与规则包组合被拒绝。真实批量训练另按授权单运行。

## 交付物

可复现实验配置、最小测试与模型清单。

## Comments
