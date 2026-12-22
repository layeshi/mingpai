Status: needs-triage

# 29　接入限时决策与提前计算

P5 · 安卓适配与真机 · [设计依据](../../../docs/mahjong-brain/07-android.md) · [需求规格](../spec.md) · [任务清单](../../../docs/mahjong-brain/10-tasks.md)

## 前置任务

[12 隔离裁判、四家玩家和随机状态](12-player-isolation.md)、[28 筛选轻量模型和安卓推理框架](28-model-export.md)

## 工作范围

将完整策略接入 Kotlin/JNI，处理普通、复杂、深度请求。提前计算绑定视角、规则与局面版本。

## 验收

改变弃牌、撤销、更换模型、跨盘、停止时均废弃旧结果。500 毫秒截止时仅交付可信动作，否则暂停。

## 交付物

离线推理入口、取消和缓存失效记录。

## Comments

- 2026-12-22 · 限时、取消、跨盘、提前计算与离线 JNI 已验证。[开发记录与待验项](../../../brain/evidence/p4-p7/README.md)
