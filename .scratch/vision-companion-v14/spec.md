Status: ready-for-agent

# Companion v1.4 长局修复与验证

2027-01-01 · 轨 1A

## 目标

基于 [v1.3 独立长局验证报告](../../brain/evidence/vision-companion-v1.3/README.md) 暴露的实证根因，在不改变规则、决策策略和模型权重的前提下，通过继承扩展 `LongGameEngine`（`brain/vision/companion/long_game.py`）完成长局高收益因果修复，并将独立长局合法首报覆盖率由 `81.45%`（`101/124`）提升至 `≥ 90%`，平均错误持续手数降至 `≤ 1.5` 手，同时补齐本人可杠/补张正例的独立验收。

## 硬性边界

- 保持 **长沙 `cs-v1` + `B10` + 现有 V24/V23 权重**不变；严禁切换 `cs-v2/CS2`、重训或更换模型权重。
- 严禁修改 V14 默认入口、V15–V23 代码、Companion v1.2 默认入口（`打开 AI 陪打.command`）、v1.3 启动器（`打开 AI 陪打 v1.3.command`）、`brain/vision/companion/{engine,recovery,kongs}.py`、`brain/vision/companion_v13/*`、`brain/evidence/` 已有归档以及 `build/companion/v13/` 原始数据与冻结快照。
- 严禁修改评分分母或弱化 `illegal=0` / `absent=0` / `stale=0` 红线；严禁针对单盘 `clip_id`、帧号或固定牌种写硬编码特判。
- 实时推理严格遵守因果律（仅使用当前及历史帧，无未来帧平滑或标注读取）。

## 两阶段验证（Gate）

- **Gate 1（开发回归验收，暂停新盲测渲染前）**：
  - 全部 `test_companion*.py` 单元测试通过（含 v1.4 新增边界测试与因果前缀不变性测试）。
  - 29 盘全量回归对照（4 旧开发 + 10 C5 + 5 v1.3 开发专项 + 10 v1.3 已开分长局）：旧盘零退化；`illegal=0`、`absent=0`、`stale=0`；10 盘 v1.3 已开分长局合法首报覆盖率 `≥ 113/124`（`≥ 91.1%`），平均错误持续段长显著低于 `3.38` 手，逐帧 P95 `≤ 200 ms`。
- **Gate 2（独立盲测验收）**：
  - Gate 1 通过后另抽全新独立牌墙（排除全部历史已开分牌墙 ≥ 366 副，包含本人明杠/暗杠/加杠/补张正例）一次性盲测并归档 `brain/evidence/vision-companion-v1.4/`。

## Comments

- 2027-01-01 已完成 Gate 1（29 盘零退化回归，159/159 单测通过，提交 `a4d106b`）与 Gate 2（13 盘全新独立牌墙 26 路配对盲测，177/177 单测通过，归档 [brain/evidence/vision-companion-v1.4/README.md](../../brain/evidence/vision-companion-v1.4/README.md)）。Gate 2 全量安全红线 `0/0/0`、`meld 151/151`、`b10_cond 111/111`、`own_supplements 4/4`、`P95 94.4 ms`；`v14-upgrade` 由 `0/9` 提升至 `5/9`。13 盘已开分，不再作为新的独立盲测集。

