Status: needs-triage

# 28　筛选轻量模型和安卓推理框架

P5 · 安卓适配与真机 · [设计依据](../../../docs/mahjong-brain/07-android.md) · [需求规格](../spec.md) · [任务清单](../../../docs/mahjong-brain/10-tasks.md)

## 前置任务

[03 验证 Kotlin 和 JNI 传递牌局数据](03-jni-roundtrip.md)、[19 恢复国标公开模型并复验首弃](19-model-parity.md)、[21 比较国标单模型、集成与 B2](21-mcr-baseline.md)

## 工作范围

比较单模型、适用的压缩精度和端侧运行库。对照输入编码、首选、数值误差与纯 CPU 兼容性。

## 验收

排除超过包预算、离线不可用、回退云端或放出非法动作的组合。报告与电脑结果差异及实际资源。

## 交付物

候选矩阵、设备记录和选型依据。

## Comments

- 2026-12-22 · 16 组 CPU 合法首选一致，选用 s2 FP16 可选研究包。真机资源待测。[开发记录与待验项](../../../brain/evidence/p4-p7/README.md)
