# 01　按候选帧核对自动比较和第一次缺口
Status: ready-for-agent

[优化计划](../../../docs/plans/2026-12-29-v18.4-vision-optimization.md) · [V18.3 输入核验](../../../brain/vision/tiles/replay_score.py) · [第 3 版变化记录](../../../brain/vision/tiles/continuity_release.py)

**先做测试。** 在拟新增的 `brain/tests/test_resume_evidence.py` 中逐墙读取 `brain/evidence/vision-continuity/revision/{history,known,independent,first,new,validation,holdout}` 和同级历史 `vision-continuity/archive`。按盘号和帧号核对 `safety/results` 的旧记录后应用新记录，避免把同一手累计两遍。先写断言，再实现统计。

1. `brain/vision/tiles/resume_score.py` 复用 `replay_score.match_plays` 和 `assess_lesson`。先断言 130 副不同牌墙、常规 243/453、专项 72/149、多报 21、比较输入错误或过晚 0、公开牌错误且未暂停 0。核对实际弃牌集合和逐手输入，不能只核对总数。
2. 新建 `brain/vision/tiles/resume_stream.cjs`，参照 [V18.3 的分支封存](../../../brain/vision/tiles/continuity_stream.cjs)。对每次本人弃牌保留候选画面、手牌、牌河、副露、未决动作编号和间隔，不向 B10 发送暂停项。封存所有规则与定缺分支后，计分端才读答案。
3. 每个未决动作按录像、连续段、动作编号和开始帧去重。按真实本人弃牌次序计算每盘首个缺口、最长连续暂停、不同受影响手数及整盘是否零合格。同一手有多个原因时保留明细，汇总只计一次。
4. 检查三组边界。1150630 第 664 帧末帧缺五条但候选第 659 帧正确。1150630 第 497 帧候选第 498 帧过晚。1790334 第 500 帧候选第 504 帧过晚。后两手均须保持拦截。

**验证命令**

```sh
.venv/bin/python -B -m unittest brain.tests.test_continuity_evidence brain.tests.test_resume_evidence
node --test brain/tests/{practice,replay,turn_order,continuity}_test.cjs
```

新测试应先因未实现而失败。完成后常规 210 次未比较必须互斥拆为 83 次候选局面与时点吻合、49 次局面错、2 次时点过晚、57 次无候选、19 次未定位。核对 15 盘零合格、27 盘全部合格。第 3 版与两轮当时的独立成绩分别报告。
