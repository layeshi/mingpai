# 09　同片消融、投入决定与独立验收
Status: ready-for-agent

[任务清单](../spec.md) · [计划](../../../docs/plans/2026-12-30-v22-vision-optimization.md) · [验收](../validation.md)

**依赖**　01、02、04 和所有拟进入主线的模块，按[验收草案](../validation.md)固定分母。03、08 仅单列。参考 `brain/vision/tiles/public_rounds.py`、`public_blind.py`、`public_report.py` 和 [V21 复算说明](../../../brain/evidence/vision-public/reproduce.md)。拟新增 `brain/vision/tiles/event_trials.py`、`event_blind.py`、`brain/tests/test_event_trials.py`、`brain/evidence/vision-event-recovery/README.md`。

1. 先写拒绝用例。重复牌墙、衍生视角跨组、替换未触发难例、按结果挑手、不同原片、缺收据、未来信息、跨段重号、策略一致冒充识别正确、手工更正混入自动，任一项出现都应令验收失败。
2. 对每个开关组保存帧级记录、首次报出、输入摘要、运行参数、时延和模型版本。比较主线模块单独开关、联合与逐项关闭后的结果。每次只变一个因素，整手按牌墙和真实截止帧去重。
3. 确认 30 个提前解除阻塞的中间帧、同名取牌、未知来源、杠牌第四张、断流和开局疑点均有回归。核对实际恢复的原因及手数。发布开发判定，列出未通过项及下一步。未通过时结束本轮联测，不自动安排新渲染。
4. 若进入新样本阶段，在全新目录登记样本生成程序、起点、排除清单、渲染设置、两版代码和模型、比较程序及评分器摘要。先测试不同后续视频不得改变相同前缀的结果。全部预测封存后统一开分。
5. 报告分批、分座位、分规则、逐盘和逐手结果。保留原十项与新增恢复指标，对每次新增、损失、过晚和误改给出具体证据。网页若接入新入口，补做撤销、切段、切规则、原视频跳转及过时建议清除回归，保持默认入口不变。

```sh
.venv/bin/python -B -m unittest brain.tests.test_event_trials brain.tests.test_public_evidence brain.tests.test_public_import
node --test brain/tests/event_book_test.cjs brain/tests/public_actions_test.cjs brain/tests/turn_order_test.cjs brain/tests/resume_test.cjs
```

**交付**　逐手复核表、逐事件证据、对照配置、封存收据与汇总报告。开发达标、独立通过、设备验证各自给结论。任一组样本不足或预设动作没有触发，明确列为未验证。

## Comments

- 2026-12-30 V22.9 开发联测与归档完成。170 盘 409/796 → 427/796，净增 18 手，去最佳盘 +12，A 常规 39/81，7 盘获益，去最佳盘 +7。常规固定暂停后下一手 2/86，三手内 3/86。最终版原合格丢失、误改、错误或过晚比较、漏停及已报改写均 0。30/30 拦截，36/36 切点通过。造错可修 9/12 修复，10 类违规全部拒绝。Python 141 项、Node 65 项通过。排除墙 326 副，建议投入新 20 盘，待用户决定，未启动渲染。见[报告与复算](../../../brain/evidence/vision-event-recovery/README.md)。
