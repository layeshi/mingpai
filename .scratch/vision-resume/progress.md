# V18.4、V19 与 V20 的实现和复核

2026 年 12 月 29 日。原始需求与停止条件保留在[提案](spec.md)和[预登记](validation.md)。[联合验证和证据目录](../../brain/evidence/vision-joint/README.md)列出候选状态。

| 任务 | 已实施与限制 |
|---|---|
| 01 | [重放和计分](../../brain/vision/tiles/resume_score.py)按 130 盘、602 手逐条核对原成绩。按录像、连续段、动作和起始帧去重。每盘首次暂停和影响手数保留在 dev-stops.json.gz |
| 02 | [来源恢复](../../brain/vision/tiles/web/resume.js)使 2661158 和 2740612 两盘恢复 3 手。2791924 与 1430697 的缺口保留。分帧碰牌和疑似第四张仅进入[复核](../../brain/vision/tiles/v20_fusion.py) |
| 03 | 2671282 一家离场后恢复两手。浏览器支持区间慢放、开局与间隔分开确认和撤销。跨手间隔确认仅对四川开放，人工与误操作结果在 [manual.json](../../brain/evidence/vision-joint/manual.json) |
| 04 | [摸入牌诊断](../../brain/vision/tiles/resume_diagnose.py)复查 352 个常规窗口。仅在原画面上局部复读，错误反例阻止其自动入账。镜头和网络对照另列于 [V19](../../brain/vision/tiles/V19.md) |
| 05 | [选样](../../brain/vision/tiles/resume_rounds.py)排除 285 副既有牌墙。[联合封存](../../brain/vision/tiles/resume_blind.py)同片运行两套视觉、两套牌谱、两组 V20 旁路和离线结果。全部校验后统一开分 |

V20 使用 agy 的 gemini-4-neon-xhigh 交付初版，由 Codex 复核、调整和接入页面。V18.4、V19 和全部前端由 Codex 完成。本轮仅进行合成视觉验证，策略训练维持暂停。

## 2026 年 12 月 29 日验收结论

20 份独立录像收据全部通过校验，常规 72 手自动合格 25→26，专项 21 手均为 17。只换牌谱没有净增益，V19 的一手增益来自单盘，去掉获益最高的一盘后净增益为零。没有达到 65% 和跨盘增益条件，按原计划结束本轮规则扩展。V14 仍为默认入口。V20 保留为复核工具。开分后 2950102 的开局人工确认恢复 4 手，单列在[人工确认记录](../../brain/evidence/vision-joint/manual-opening.json)。
