Status: ready-for-agent

# 从录像定位本人弃牌

从录像定位本人弃牌。按该时刻的玩家视角调用 C++ 麻将大脑比较合法选项，解释实际选择，无效时撤回。

## Comments

[弃牌比较](../../../brain/vision/tiles/lesson.cpp)与[网页教学](../../../brain/vision/tiles/web/teaching.js)已接入。按本人出牌前的快照调用 B10，比对实际弃牌的步骤留在浏览器。Chrome 直接识别长沙 1520520 的 4 次出牌。更正、迟到响应、切换规则与断流均核查撤回。详见[试用说明](../../../brain/vision/tiles/V18.md)。

首测 11 次比较中有 2 次输入错误或过晚。修订后同盘回归为 13 次比较、0 次输入不合格。保留首测原始结果和[还原脚本](../../../brain/vision/tiles/replay_original.py)。规则需由用户选择，未实测的 cs-v2 录像不计入 cs-v1 的结果。
