Status: ready-for-agent

# 02　打通电脑与安卓的 C++ 最小构建

P0 · 共享核心与工程基础 · [设计依据](../../../docs/mahjong-brain/README.md) · [需求规格](../spec.md) · [任务清单](../../../docs/mahjong-brain/10-tasks.md)

## 前置任务

无

## 工作范围

保留现有概念片源码，新增共享核心与电脑端测试入口，建立安卓 ARM64 构建入口。

## 验收

从干净目录构建两种目标，电脑测试执行成功，安卓原生产物可定位，缺工具时报告具体版本和步骤。

## 交付物

构建说明、版本清单和构建日志。

## Comments

- P0/P1 首次本地核查。Mac C++17 干净构建和 CTest 通过，已写入[Android ARM64 构建入口](../../../brain/README.md)。未找到本地 NDK，安卓产物未验证。

- 2026-12-22 · 开发验收通过。Mac 干净构建、NDK r27d API 31 ARM64 原生库构建通过。[复现命令与证据](../../../brain/evidence/README.md)
