Status: needs-triage

# 02　四川血战外部模型与首盘对账

[任务索引](../spec.md) · [执行计划](../../../docs/plans/2026-12-23-brain-external-evaluation.md)

## 前置任务

无，可先核验资源

## 工作范围

固定第三方提交、模型摘要及许可。核对模型输入、动作编码和各阶段实际用到的策略。将适配逻辑置于 brain/lab/external/sichuan.py，沿用 brain/include/regional.hpp 的玩家视角。

## 验收

先在源引擎生成一盘并回放，导出真实牌序。用 brain/tests/regional_test.cpp 复验发牌、每步合法性、离场与逐笔分数，补齐过和、双和、抢杠、杠分和查叫判例。对手只能读取当前玩家视角。

## 交付物

固定版本及运行记录、首个分歧或完整对账表。权重不可用时可用独立规则策略验证接口，明确标出神经网络未测。

## Comments

- 2026-12-23 · 源引擎重放 57 动作、7 笔账一致。庄家初始手牌数不同，改在 sc-v1 接入外部 ONNX 策略，完成 4 墙和 100 墙对战。[结果与复现](../../../brain/evidence/external/README.md)
