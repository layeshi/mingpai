Status: ready-for-agent

# 42　制定视觉与记牌的独立样本方案

P8 · 视觉与眼镜 · [设计依据](../../../docs/mahjong-brain/07-android.md) · [需求规格](../spec.md) · [任务清单](../../../docs/mahjong-brain/10-tasks.md)

## 前置任务

无

## 工作范围

分开手机输入、视频回放和眼镜观察。设计遮挡、重复牌、反光、错序、断流与改牌案例，记录练习和录样授权边界。

## 验收

同一盘相邻帧不能跨集合。未授权时只使用合成案例，明确原片、裁剪件、保存与删除范围。

## 交付物

采样脚本、独立标注规范与授权模板。

## Comments

- 2026-12-23 · [采样脚本](../../../brain/vision/sample.py)及[标注和授权模板](../../../brain/vision/README.md)已交。合成 12 帧每五帧采样得到 3 张，验证重复文件和无授权均被拒绝。 [第二轮记录](../../../brain/evidence/round2/README.md)
