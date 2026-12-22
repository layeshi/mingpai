Status: needs-triage

# 33　实现一人对三名 AI 的模拟对局

P6 · 无摄像头训练应用 · [设计依据](../../../docs/mahjong-brain/07-android.md) · [需求规格](../spec.md) · [任务清单](../../../docs/mahjong-brain/10-tasks.md)

## 前置任务

[13 用外部牌谱重放核验 M1](13-replay-m1.md)、[14 建立 B0、B1、B2 固定对手](14-base-opponents.md)、[29 接入限时决策与提前计算](29-mobile-runtime.md)

## 工作范围

复用四人裁判与玩家视角，支持合法响应、过牌、终局和新开一盘，显示当前玩法与策略版本。

## 验收

从发牌到结算无相机无网络可用，玩家切换和后台恢复不泄漏他人暗牌，下一盘无旧提示。

## 交付物

可完成整盘的手机包和复现记录。

## Comments
