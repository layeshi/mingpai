# V22 视频牌局识别与历史纠错（修订治理版）

[实施计划](../../docs/plans/2026-12-30-v22-vision-optimization.md) · [复核数据](baseline.md) · [验收草案](validation.md) · [V21 原结果](../../brain/evidence/vision-public/holdout/README.md)

**范围与治理**　保留 V21 同片对照与 V14 默认入口，严禁改动无关未提交改动（CS2/竞技场/安卓/虚拟摄影台）。每项任务均由统筹方下发白名单工单、Codex（`gpt-6.3-astra` / `xhigh` / `fast`）执行、统筹方独立复跑验收后方可通过。

| 编号 | 阶段/优先级 | 依赖 | 首要交付 |
|---|---|---|---|
| [01 固定基线与精简可控错误](issues/01-baseline.md) | Wave 1 · P0 | 无 | 170 盘清单、0/86 恢复与 71/73 复算、15–20 条精简可控错误单测 |
| [02 极薄牌谱更正协议与稳态门控](issues/02-ledger.md) | Wave 2 · P0 | 01 | 极薄修订接收接口（禁叠重启发式）、历史已解/当前稳定/允许比较三层门控、30 中间帧防护 |
| [03 分级 B10 决策敏感度](issues/03-decision.md) | Wave 2 · P0 旁路 | 01 | 拆开封闭真实争议（Tier 1 全等 / Tier 2 首选一致）与全 27 牌压测，独立计分 |
| [04 摸入牌、吃碰余牌与零重训软概率](issues/04-hand.md) | Wave 2 · P0 | 01 | `soft_faces.py`（零重训保留现有 `faces.onnx` Top-K 软分）+ `draw_witness.py` 独立摸牌/吃碰余牌核实 |
| [05 桌面配准和原位空缺负证据](issues/05-table.md) | Wave 3 · P1 | 01，接入依赖 02 | 抗转头局部桌面配准、明确空桌布 vs 遮挡判别、3/6/12 秒短窗局部重建 |
| [06 公开规则约束的局部联合解码](issues/06-decode.md) | Wave 4 · P1 | 02、04、05 | 公开规则校验（不依赖暗牌/牌墙）+ 局部多分支因果解码，打通 V22A 端到端自愈 |
| [07 整排读牌、手臂动作与难例训练](issues/07-perception.md) | Wave 5 · V22B | V22A 消融缺口 | 针对 V22A 剩余失分项补强左家小副露整排、手臂接触动作或针对性难例训练 |
| [08 采集、清晰帧缓存与多模态预研](issues/08-capture.md) | Wave 5 · V22B 独立 | 01、04 | 同墙对照验证环形缓存/清晰帧/高清 ROI 对未见摸牌的补回能力 |
| [09 同片消融与验收归档](issues/09-validation.md) | 收口 · P1 | 所有入选模块 | 170 盘全量消融、前缀不变性与零退化审计、V22A/V22B 决策报告 |

## 交接约定

- 01 完成后可并行研究 02、03、04 和 05 的取证部分。单人先做 02、04，03 不接入自动放行。06 先接原观测，之后加入 05。07 和 08 没有收益时允许关闭，不拖延纯视频验收。
- 视觉端提供连续段、观测编号、区域与相对座位、牌面候选、首次观测时间、确认时间和证据引用。缺视野与空位分开。每项更正包含被替代的动作、依赖和生效时间，不能改早先已经封存的输出。
- 牌谱只按确认事件更新，保留独立观测以便核查。规则层不持有裁判牌墙，决策层只接受指定策略所需的已知字段。未解决的影响范围、局面变化或断流都要传递到比较端。
- 新运行目录建议按 `build/v22/<run-id>/<variant>/` 隔离，汇总拟存 `brain/evidence/vision-event-recovery/`。每项先写反例，执行对应测试确认失败，再做最小改动、重跑、记录失败与处理耗时。后续需要提交时按任务分别检查文件范围，禁止混入其他工作。
- 旧片纯自动、故意造错、策略敏感度、变更采集、辅助确认、专项和新片结果分别归档。下列任务中拟新增的文件和测试命令是实施接口，当前尚未创建。

## 现有基准检查

在仓库根目录执行。2026 年 12 月 30 日本机复核通过 Python 77 项和 JavaScript 47 项。它们覆盖既有能力，V22 需要另补各项反例。

```sh
.venv/bin/python -B -m unittest brain.tests.test_public_evidence brain.tests.test_public_audit brain.tests.test_lesson_policy brain.tests.test_resume_hand brain.tests.test_meld_evidence brain.tests.test_v20 brain.tests.test_adaptive_sample
node --test brain/tests/public_actions_test.cjs brain/tests/replay_test.cjs brain/tests/turn_order_test.cjs brain/tests/resume_test.cjs
```
