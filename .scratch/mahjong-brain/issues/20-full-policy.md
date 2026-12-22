Status: needs-triage

# 20　把国标策略接入完整模拟对局

P4 · 模型复现与增强验证 · [设计依据](../../../docs/mahjong-brain/03-decisions.md) · [需求规格](../spec.md) · [任务清单](../../../docs/mahjong-brain/10-tasks.md)

## 前置任务

[13 用外部牌谱重放核验 M1](13-replay-m1.md)、[14 建立 B0、B1、B2 固定对手](14-base-opponents.md)、[19 恢复国标公开模型并复验首弃](19-model-parity.md)

## 工作范围

映射吃碰杠和过等动作与参数，对模型输出施加规则校验。保留无模型、加载失败和未知动作的可靠出口。

## 验收

从首弃扩到完整对局，重点检查自摸绝张、非法和牌及多人响应。报告模型失效与规则兜底次数。

## 交付物

可固定版本的 B5 候选及回放。

## Comments
