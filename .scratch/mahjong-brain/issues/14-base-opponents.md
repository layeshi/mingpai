Status: needs-triage

# 14　建立 B0、B1、B2 固定对手

P3 · 算法竞技场首期 · [设计依据](../../../docs/mahjong-brain/05-arena.md) · [需求规格](../spec.md) · [任务清单](../../../docs/mahjong-brain/10-tasks.md)

## 前置任务

[12 隔离裁判、四家玩家和随机状态](12-player-isolation.md)

## 工作范围

实现随机合法、基础牌理、向听与进张三种策略，为吃碰杠过和并列动作提供可复现选择。

## 验收

三种策略能走完整盘并记录版本与种子。变换座位后重新初始化，不读取未授权信息。

## 交付物

对手快照和完整对局样本。

## Comments
