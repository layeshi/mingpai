# 03　四川和牌离场后按具体证据恢复回合
Status: ready-for-agent

[先完成基线核对](01-audit.md) · [在场座位与顺序](../../../brain/vision/tiles/web/turn_order.js) · [离场确认与回看](../../../brain/vision/tiles/web/continuity_review.js)

**先写反例。** 在 `brain/tests/resume_test.cjs` 复现 1740862 第 303 帧、1640169 第 330 帧、2770338 第 233、337、415 帧。增加两条间隔同时存在、来源编辑、多人离场和断流用例。一处确认不能使另一处待核失效。

1. 在拟新增的 `brain/vision/tiles/web/resume.js` 分别记录上次确认的行动者、仍在场的座位、下一个合法行动者、接收副露、亮牌和实际落点。比对发生帧、首次看清帧和报出帧，先判断间隔是否由迟报造成。
2. 核查 2671282 的 463–492 帧。只能在间隔两端的动作和中间变化均有证据、期间没有待核副露或未解释的牌河增减、在场顺序一致时解除这一条。长时间看不到牌桌时继续暂停。不能用经过时长或跳过座位推定和牌。
3. 在拟新增的 `brain/vision/tiles/web/resume_review.js` 让使用者能回看同一个缺口的起止画面、来源和成组。确认前展示受影响的后续手数，确认后展示实际恢复手数和仍需处理的问题。确认只绑定本段、证据版本和该动作。撤销、改规则、切换弃牌、拖动和换片后清除旧建议。
4. 在 `brain/tests/resume_ui.cjs` 复核人工确认与自动恢复。以 2770338 为例，单独确认断点只准恢复第 233 帧，后两手的独立长间隔仍须处理。用 1740862 检查误放风险，用 2691179 检查同一手多个待核项不能重复计分。

**验证命令**

```sh
node --test brain/tests/{turn_order,continuity,resume}_test.cjs
.venv/bin/python -B -m unittest brain.tests.test_resume_evidence
```

候选桌面入口接好后，按 [V18.3 浏览器核查](../../../brain/vision/tiles/V18.3.md) 的 Chrome 设置运行 `node brain/tests/resume_ui.cjs "$U" build/v183/revision`，其中 `U` 指向候选服务。分别报告他家离场 0、1、2 家时的自动合格、错误和人工更正次数。当前常规基线依次为 101/156、45/107、8/55。
