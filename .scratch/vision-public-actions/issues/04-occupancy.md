# 04　核对吃碰后的手牌、牌河和副露占位
Status: ready-for-agent

依赖 [01](01-audit.md)。与 02、03 并行，单独统计本项效果。优先复核[机位 0 的四盘](../../../brain/evidence/vision-public/baseline/机位与原片.csv)，其中 2930631 与 3020534 没有超量。核对时区分投影重叠和记忆残留，保留异机位 3060131 作反例。拟新增 `brain/vision/tiles/occupancy_review.py` 和 `brain/tests/test_occupancy_review.py`。先读 [TurnMemory.after_call](../../../brain/vision/tiles/turn_memory.py)、[分区检查](../../../brain/vision/tiles/position_check.py)、[成组确认](../../../brain/vision/tiles/verified_sets.py) 和 [整手连续性](../../../brain/vision/tiles/resume_hand.py)。

1. 先写会失败的测试。本人碰后原手牌两张仍被记住、本人吃后只搬走实际贡献的两张、第四张仍在别家牌河、来源不明、重复报出、同名牌换号、补杠、切段和两帧连续错读。证据不足的例子应保持暂停。
2. 逐帧列出每种牌原位置、转移依据、确认时间与新位置。核对 `after_call` 和 `step` 的更新顺序，以及 `position_check.py` 的 `separate_row` 记录。若动作成立，同一实体只转移一次。若无法确定第四张归属，标明冲突，不靠四张上限倒推出牌面或删除旧记录。
3. 用[超量帧表](../../../brain/evidence/vision-public/baseline/超量帧.csv)复查 3030432 第 251–292 帧二万、2920315 第 304–313 帧一筒。另查 3030432 的三段五万冲突共 100 帧及 3060131 第 402–405 帧九筒。两盘都要保护仍在左家牌河的真实同名牌，不能优先删除最早的记录。
4. 按连续时间段和受影响弃牌分别计数。超量发生在本人前一动作至出牌前的窗口内，本轮只涉及 2920315 第 305 帧、3030432 第 252、522 帧和 3060131 第 409 帧。最后一手还需单独核对来源。若只减少超量而没有恢复可比较局面，原样报告。
5. 逐手查本人吃碰后无候选的 2920315 第 305 帧、2941790 第 236 帧、3030432 第 252 帧。与 [06](06-adaptive.md) 交叉核对摸入牌读对但整手不可用的 3030432 第 522 帧。复跑 2160752 连续两帧错读七条为一条的反例。以遗漏、误判、重复的真实牌数和已保留正确局面共同验收，不得通过清空记忆、跳帧或扩大暂停来清零。

```sh
.venv/bin/python -B -m unittest brain.tests.test_occupancy_review brain.tests.test_resume_hand brain.tests.test_joint_vision
```

**建议验收**　对照 156/9,016 帧，分盘列出冲突减少、移位、重复及新增漏牌。保留超量目标为零，错误解除暂停、破坏已合格手和迟到放行均须为零。只有通过前缀一致性和保护反例后才进入联合试验。

## Comments

2026-12-29　常规 156/9,016 帧降至 0，核对原有真牌与新增位置。单用此项没有恢复自动合格手，未改写历史观测的 221 和 9 帧冲突。详见 [消融](../../../brain/evidence/vision-public/ablation.json)。

2026-12-29　新增[开分后试验](../../../brain/evidence/vision-public/post-score/README.md)，重放 170 盘，只在 3771407 消除 57 个重复位置。全部 796 手判定不变。独立证据仍不足，未启用。
