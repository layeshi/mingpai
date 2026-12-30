# 02　让历史更正生效，同时保护当前局面
Status: ready-for-agent

[任务清单](../spec.md) · [计划](../../../docs/plans/2026-12-30-v22-vision-optimization.md) · [验收](../validation.md)

**依赖**　[01](01-baseline.md)。参考 `brain/vision/tiles/turn_memory.py` 的 `RiverSeatReview` 和 `web/replay.js` 的 `seatRechecks`。拟新增 `brain/vision/tiles/web/event_book.js`，继承 `web/public_actions.js`，由独立 `brain/vision/tiles/event_stream.cjs` 接入。测试拟放 `brain/tests/event_book_test.cjs`。保留旧入口。

1. 先写两个时点断言。3690766 的第 455、514 帧不得使用第 570 帧的新证据。给定已核实的更正通知，后续第 572、624、708、747 帧应能独立复现。它们是接口测试，自动寻找证据的结果另报。
2. 在同一连续段中仅对相同牌面、同一位置连续性或可复核的换号产生候选。重新核实桌面归属、相邻行动与在场座位，保留冲突。加入 3551736 的座位来回变化、同名真牌、原位被遮挡的反例。不能直接采用试验的 0.90 分数。
3. 区分动作发生和更正证据齐全的时间。更正附原动作引用、失效条件和证据帧。只重算受影响的后续记录，保留无关疑点。撤销、切段、手动编辑后清理不再成立的证明。
4. 检验三个独立条件。历史疑点已解决，眼下动作已稳定，比较输入完整且合法。仅第一项成立时继续观察。将 30 个原来提前解除阻塞的中间帧作为反例，另报原始差异、对外宣称稳定的错误帧和错误建议，防止通过隐藏状态掩盖问题。
5. 以相同视频前缀拼接不同后续动作，逐帧检查已报内容不变。导出 `corrections.jsonl`、`stability.csv`、更正前后首个不一致帧和影响手数。

```sh
node --test brain/tests/event_book_test.cjs brain/tests/public_actions_test.cjs brain/tests/resume_test.cjs brain/tests/replay_test.cjs
```

**通过**　无更正时与冻结 V21 一致。输入同一更正两次只生效一次，原有独立疑点不丢，30 个中间帧均不对外判为稳定。若仅一个样例获益，保留接口和反例，自动更正规则不晋级。

## Comments

### 2026-12-30　V22.2 执行记录（待统筹方独立验收）

- 新增 `brain/vision/tiles/web/event_book.js`、`brain/vision/tiles/event_stream.cjs` 和 `brain/tests/event_book_test.cjs`。沿用 V21 的牌谱、顺序核对和比较输入，保留首次报出的快照。未改旧入口。
- 观测行的 `revisions` 数组接收 `basis.verified=true` 的通知。座位复核用 `kind=seat_rechecked`，按原动作键、发生帧和 `payload` 中的 `id/code/from_seat/seat` 核对。`invalidated_by` 列出额外依赖的动作键。生效不早于取证和接收两者中较晚的一帧。同段按 `revision_id` 去重，`revoke`、`conflict`、原生复核和相关编辑、撤销、重做可使证明失效，切段清空。3551736 的六次座位来回变化未产生修订，独立杠疑点保留。
- 3690766 单盘接口测试显式注入第 570 帧的已核实更正，送达两次，生效一次。455、514 仍暂停。572、624、708、747 四手分别用 570、623、703、744 取证，原有两手保留，六手均核对本人手牌、四家公开牌和 B10 输入。无错误、迟到比较或已报比较变化。此结果仅验证接口，未启用自动找证据的规则。
- 全盘 804 帧，公开牌原始误差从 426 帧降至 229 帧，首个误差均为 188。两版首次差异在 570。202 帧旧阻塞解除，其中公开牌仍有误的 30 帧与 `prefix.json` 逐一相同，29 帧观察中、1 帧手牌过期，全部动作未稳且禁止比较。另有 8 帧动作已稳但历史未解，仍禁止比较。19 个允许取证的帧均核对无误。
- 冻结 20 盘的三种观测流各 12,034 帧，零修订与 `public_stream.cjs` 逐字段全等，另与封存 candidate、control 输出核对。9 个截断点复算，在 569、631 后拼接 3551736 的后续观测，所有前缀快照、门控和已发比较均一致。
- 本工单指定的四文件 Node 测试通过 47/47。运行 `node brain/tests/event_book_test.cjs --export` 复算并写入 `build/v22/02-ledger/` 下的 `summary.json`、`corrections.jsonl`、`stability.csv`。CSV 门控按当前帧判定，`issued_views` 记录本帧首次报出的既往取证结果。
