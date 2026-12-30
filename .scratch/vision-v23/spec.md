# V23 牌局识别攻坚任务清单

Status: ready-for-human

2026-12-30　V23.4 已完成 [170 盘开发验收](../../brain/evidence/vision-v23/README.md)。自动选择 V23-core，459/796，A 常规 58/81，B 常规 48/72。两个单开均无未见墙净增，双开另有一次明杠误记为碰，候选均关闭。候选安全项全零，100/100 个新增手切点通过。排除集 326 副。[新 20 盘预登记](../../brain/evidence/vision-v23/blind-prereg.md) 待终审，未选样、未渲染。

[V23 实施计划](../../docs/plans/2026-12-30-v23-vision-optimization.md) · [V22 验收归档](../../brain/evidence/vision-event-recovery/README.md)

| 编号 | 波次 | 依赖 | 允许新增文件 | 核心交付 |
|---|---|---|---|---|
| V23.1 | Wave 1A | V22.5 | `continuity_witness.py`, `test_continuity_witness.py` | 四川换三张空桌开局证明 + 慢节奏长间隔桌面守恒证明（拒识中途开录与 `1740862` 漏碰） |
| V23.2 | Wave 1B | V22.7 | `train_v23_strip.py`, `train_v23_action.py`, `test_v23_training.py` | 严格隔离 C 组 92 训练墙（禁碰 A/B 墙）的 PyTorch MPS 2D 整排 CNN 与 2D+T 遮面动作 CNN 训练及 ONNX 导出脚本 |
| V23.2-GPU | Wave 2A | V23.2 | `build/v23/weights/{strip_v23,action_v23}.onnx` | 宿主机 MPS GPU 实训、ONNX OpenCV 等价校验与 24 留出墙审计 |
| V23.3 | Wave 2B | V23.1, V22.6 | `web/v23_book.js`, `v23_stream.cjs`, `v23_decode.py`, `v23_book_test.cjs`, `test_v23_decode.py` | 补杠来源继承、自摸和牌离场、迟到成组链、空桌开局与慢间隔闭环解码（不动 V22 冻结文件） |
| V23.4 | Wave 3 | V23.2-GPU, V23.3 | `v23_perception.py`, `v23_trials.py`, `test_v23_trials.py`, `brain/evidence/vision-v23/` | 接入 MPS 实训 ONNX 权重，170 盘全量消融（V21 vs V22 vs V23）、前缀不变性、十项指标与新 20 盘盲测就绪包 |
