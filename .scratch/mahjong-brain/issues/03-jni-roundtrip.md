Status: needs-triage

# 03　验证 Kotlin 和 JNI 传递牌局数据

P0 · 共享核心与工程基础 · [设计依据](../../../docs/mahjong-brain/07-android.md) · [需求规格](../spec.md) · [任务清单](../../../docs/mahjong-brain/10-tasks.md)

## 前置任务

[01 定义规则版本与玩家视角的数据契约](01-contracts.md)、[02 打通电脑与安卓的 C++ 最小构建](02-shared-build.md)

## 工作范围

加入最小双端调用，传入玩家视角与版本，返回校验结果，分离界面线程和计算。

## 验收

相同样例在两端得到相同牌码和错误分类。重复调用后取消、退出、换盘均不投递旧结果。

## 交付物

双端对照表及取消测试。

## Comments

- P0/P1 首次本地核查。Mac 的 Kotlin 2.0.20、JDK 21 与 JNI 对照七次调用，换请求和关闭后不投递旧结果。尚待安卓设备验证。
