Status: ready-for-agent

# 固定计分与选样

固定计分与选样。全分母核算，复核 14 例，逐盘记录纠错和建议有效性，提供复算和试用入口。

## Comments

[计分程序](../../../brain/vision/tiles/replay_score.py)与[选样](../../../brain/evidence/vision-replay/selection.json)已固定。[历史 24 盘](../../../brain/evidence/vision-replay/DEVELOPMENT.md)全部复核，自动结果与操作测试分开。发现旧手牌与迟到落牌的衔接问题后，在读取任何新盘成绩之前单独保留首盘早期 V18 预测，更新观察程序校验并重跑新盘的 V18。八盘牌墙保持原选样。

首轮盲测、修订回归和另选八盘的独立检查均已完成。[验收报告](../../../brain/evidence/vision-replay/README.md)分列结果、分母、比较覆盖与更正成本。独立检查 41 次真实弃牌全定位，另有 2 次多报未产生比较。15 次比较的输入合格，未暂停但公开牌错误 0 次。出牌前全对 32/41，手牌与牌谱全对 25/41，原检查点全对与牌河也未达标。保留 V14 默认入口，实机另验。
