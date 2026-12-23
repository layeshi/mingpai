Status: needs-info

# 03　长沙导出样本与第三方策略核验

[任务索引](../spec.md) · [执行计划](../../../docs/plans/2026-12-23-brain-external-evaluation.md)

## 前置任务

无，可先核验文档与已有样本

## 工作范围

登记黄金岛导出途径与使用条件，检查脱敏样本是文本事件、可还原记录还是回放编号。另查 Mjlab 公开信息模式和可用权重。将导入逻辑置于 brain/lab/external/changsha.py。

## 验收

先在 brain/tests/test_changsha_import.py 验证缺失手牌、缺失余墙、开杠补两张等反例，核对第一处不兼容动作。检验起手胡、补张与开杠、二五八将、扎鸟各一例。

## 交付物

字段清单、首份可用样本或具体缺项。没有获准样本时交付测试用合成反例，单独标明真人导入待验。

## Comments

- 2026-12-23 · Mjlab 两次源局生成一致，首弃可核对，后续逐席响应不全。暂无可用模型权重或黄金岛获准样本。[结果与复现](../../../brain/evidence/external/README.md)
