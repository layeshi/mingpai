Status: needs-triage

# 34　实现逐步复盘与不同策略比较

P6 · 无摄像头训练应用 · [设计依据](../../../docs/mahjong-brain/03-decisions.md) · [需求规格](../spec.md) · [任务清单](../../../docs/mahjong-brain/10-tasks.md)

## 前置任务

[32 交付无需相机的单手练习](32-manual-practice.md)、[33 实现一人对三名 AI 的模拟对局](33-practice-game.md)

## 工作范围

保存获准的牌码与选择依据，定位关键动作，支持逐步回看、替代动作、切换已安装策略和删除。

## 验收

模拟替代动作后原盘不变。隐藏未来结局后解释相同，无充分证据时允许并列，不将模型偏好变成胜率。

## 交付物

复盘入口、示例报告与删除验证。

## Comments
