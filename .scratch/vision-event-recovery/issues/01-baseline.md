# 01　固定基线并制作可控错误对照
Status: ready-for-agent

[任务清单](../spec.md) · [计划](../../../docs/plans/2026-12-30-v22-vision-optimization.md) · [验收](../validation.md)

**起点**　[已复算的口径](../baseline.md)。阅读 `brain/vision/tiles/public_audit.py`、`public_detail.py`、`resume_score.py` 和 `public_stream.cjs`。拟新增 `brain/vision/tiles/event_audit.py`、`brain/tests/test_event_audit.py`。仅在评测进程加载标注。

1. 写分母、去重和跨段反例。两处疑点影响同一手只计一次，同一盘的多个时点不能当作多盘。保存规则、样本组、牌墙、实际弃牌截止、证据完成时间和首次报出时间。
2. 从常规和专项各自的封存输出建立只读清单，按牌墙与本人弃牌前末帧配对。核对前方输入是否一致，缺观测时标为不可验证。历史仅有旧视觉时，只比较可重放的模块。
3. 在原观测副本里分别替换一次归属座位、保留一张已被取的弃牌、漏一次成组或制造一次跟踪换号。每次只改一个因素。同时送入完全正确的对照。按预先规定的可观察事件选点，隐藏改动位置、错误类别及答案，不向运行端提供题号。
4. 另做证据不足的对照，例如遮挡覆盖取牌和原位复现全过程。区分识别到疑点、正确修复、首次恢复合格、仍无法确认和误改。验证末手无下一手、重复疑点、跨段同编号。不要以整盘结束为成功恢复时间。
5. 输出 `baseline.json`、`turns.csv` 和 `fault-pairs.json`，自然出错与注入错误分别汇总。先逐手再按盘统计。同一疑点的恢复手数不能重复累加。

```sh
.venv/bin/python -B -m unittest brain.tests.test_event_audit brain.tests.test_public_audit brain.tests.test_public_evidence
```

**通过**　未改输入时重现 606 手常规与 190 手专项，恢复统计吻合 0/86 和 71/73。记录从首次疑点到首次恢复的手数、下一手及三手内恢复、至终盘未恢复数。没有足够后续机会的单列。所有注入副本按原牌墙分组。

## Comments

### 2026-12-30　V22.1 执行记录（待统筹方独立验收）

- 新增 `brain/vision/tiles/event_audit.py`、`brain/tests/test_event_audit.py`。运行 `.venv/bin/python -B brain/vision/tiles/event_audit.py --out build/v22/01-baseline` 生成 `baseline.json`、`turns.csv`、`fault-pairs.json`。连续两次生成的三份文件各自 SHA-256 一致。
- 核对 170 副唯一牌墙的原片和封存观测收据，逐手复核 796 个截止帧。A、B、C 常规分别合格 26/81、33/72、248/453，专项分别合格 9/20、17/21、76/149。C 沿用历史观测。常规 116 手吻合仍暂停，末手 30 手单列，余下 35 盘 86 对的下一手合格 0/86，按时候选延续同疑点 71/73。
- 按 V21 每盘首次局面不符或吻合仍暂停固定起点，常规共 73 盘。6 盘下一手恢复，1 盘隔两手恢复，41 盘有后续机会但至终盘未恢复，25 盘无后续机会。CSV 中 frame、source、reported 分别为弃牌前末帧、证据帧和首次报出帧。
- 造错单列 18 副墙，每副一对。座位替换、保留已取弃牌、漏成组、跟踪换号、遮挡未知、干净对照各 3 对。评分端核实 54 个对照快照的公开牌，运行回调仅接收单侧逐帧公开观测。未渲染、未训练。
- `.venv/bin/python -B -m unittest brain.tests.test_event_audit brain.tests.test_public_audit brain.tests.test_public_evidence` 通过 22 项。前缀检查接口已测，原归档缺少截断和替换后续画面的配套输出，基线该项记为 null，未认定整片前缀验收通过。
