# V17 记牌复核与练习牌谱

从 V16 提交 `91edc11` 开始。依照 [V16 的实际问题](../../brain/evidence/vision-recovery/README.md)和[练习牌谱计划](../../docs/plans/2026-12-26-vision-optimization.md)，分别检验视觉记录与人工更正。识别只接收已拍到的画面。不得将裁判、后续读数或人工更正喂给观察程序，也不得因为合计超过四张而删牌。旧版与策略训练保持不变。

1. [复核跨区转移](issues/01-transfer.md)
2. [小牌与离手](issues/02-sets.md)
3. [弃牌落点](issues/03-landings.md)
4. [可撤销的练习牌谱](issues/04-record.md)
5. [历史复算、三组新盘与试用入口](issues/05-evaluation.md)

[选样、计分和停止条件](selection.md)。真实手机和眼镜验证单列。

## 实施结果

五项均已实现并测试。[独立常规验证](../../brain/evidence/vision-verify/README.md)较 V16 多对 2 个完整局面检查点。完整局面、牌河和超量仍未达建议线。提供 [V17 试用与复算](../../brain/vision/tiles/V17.md)，保留 V14 默认入口，不追加选盘。
