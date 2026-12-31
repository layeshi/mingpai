Status: ready-for-agent

# Companion v1 — 长沙麻将 AI 陪打视觉系统需求规格

详细架构与目标见 [2026-12-31-changsha-companion-v1.md](file:///Users/mac/images/projects/AI-glass/docs/plans/2026-12-31-changsha-companion-v1.md)。

## 约束与边界

1. **零新渲染**：100% 复用磁盘已有 96 盘长沙录像（`TRAIN_CAL` 50 盘，`DEV_CS` 36 盘，`BLIND_CS` 10 盘锁定）。
2. **严格隔离**：
   - `TRAIN_CAL` 视觉模型训练可用 106 盘 `C_train_cal` 视频 + `v07/main` 20 训练墙，与 `A` / `B` / `C_heldout_24` / `v23_blind` 0 牌墙重叠。
   - `BLIND_CS`（`build/v23/blind/` 10 盘长沙）在 Wave C1–C4 期间严禁读取其 `events.json`、`frames.jsonl`、`record.json` 或任何评测结果，仅在 Wave C5 一次性解封运行。
3. **绝对非破坏**：
   - 新代码全部置于 `brain/vision/companion/` 及 `brain/tests/test_companion_*.py`，临时输出置于 `build/companion/`，最终归档置于 `brain/evidence/vision-companion-v1/`。
   - 严禁修改 V14 默认入口、V15–V23 冻结代码或工作区既有未提交文件。
4. **4 GB 内存与因果性**：
   - 实时陪打每手决策仅使用 $\le f_{\text{deadline}}$ 帧（严格因果，允许用新证据回溯修正历史）；离线双向平滑单独计分。
   - 峰值 RSS ≤ 4,096 MB；所有新 ONNX 模型必须通过 OpenCV 5.1.0 DNN 导出精度校验（max abs err < 5e-4）。

## 波次任务

- **Wave C1**：`manifest.py` + `metrics.py` + `baseline.py` + `test_companion_c1.py`（盘点与 `DEV_CS` V21/V23 陪打基线）
- **Wave C2**：`engine.py` + `test_companion_c2.py`（纯 Python 滚动自愈概率牌局引擎 + 吃碰杠胡提醒 + 离线双向平滑）
- **Wave C3**：`vision_v24.py` + `train_faces_v24.py` + `train_finder_v24.py` + 主机 MPS 训练 + `test_companion_c3.py`
- **Wave C4**：`eval_runner.py` + `DEV_CS` 全链路融合消融与调优定型
- **Wave C5**：`BLIND_CS` 10 盘一次性独立盲测与 `brain/evidence/vision-companion-v1/` 归档
