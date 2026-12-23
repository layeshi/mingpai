# 长沙与四川 · 首轮外部评测

2026-12-23 · Mac 本机 · [计划](../../../docs/plans/2026-12-23-brain-external-evaluation.md) · [两套桌规](../../../docs/mahjong-brain/11-practice.md)

本轮只评测已有策略，未训练、调参或更换默认版本。长沙和四川各有 100 副独立牌墙的开发预试。两组净得分差的 95% 区间均跨零。**两种玩法都没有足够证据证明 B11 净得分更高或更低。真人牌谱各 0 盘，真人牌力未测。**

## 复盘入口

在仓库根目录执行。查看随项目保存的四组报告、导入明局单盘样例和内部对照均无须第三方模型。

```sh
cmake -S brain -B build/external-eval -DCMAKE_BUILD_TYPE=Release
cmake --build build/external-eval --target region_exam regional_test mingju_match mingju_audit --parallel 4
ctest --test-dir build/external-eval -R '^regional_(test|exam)$' --output-on-failure
python3 brain/arena/server.py --binary build/external-eval/mingju_match --store build/external-eval/store --regional-dir build/regional-reports --port 8766
```

打开[长沙与四川对战复盘](http://127.0.0.1:8766/regional.html)。选择玩法和报告，默认进入该组最大退步盘。选择一个座位，点击「首次分歧」，对照当时手牌与合法动作，再点「从此处接管」查看预先计算的分支。保留该步其余三席同时作出的响应，下一步起由 B11 和三名地方规则策略重新决策。「还原原局」回到原记录的第一处可选决策。明局只向策略传递玩家视角，复盘者可切换座位。

## 结果

新生成的 100 墙种子为 20261224 至 20261323，每个版本轮换四座，共 400 盘，双方共 800 盘。两版分别对相同三名明局地方规则策略。按墙取四座平均差，整墙重采样 2,000 次。所有成绩只适用于相应桌规和阵容。

| 玩法与版本 | 每盘净得分 | 和牌率 | 放铳率 | 放铳盘平均损失 | 最长一步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [长沙 B11](cs-100/report.json) | +0.505 | 37.00% | 13.25% | 2.04 | 3.97 ms |
| 长沙 B10 | +0.700 | 37.25% | 14.00% | 2.09 | 4.05 ms |
| [四川 B11](sc-100/report.json) | +0.115 | 71.25% | 31.25% | 1.47 | 4.07 ms |
| 四川外部 ONNX 适配版 | +0.300 | 80.00% | 34.75% | 1.45 | 3.30 ms |

- [长沙逐墙记录](cs-100/walls.jsonl)中 B11 减 B10 为 −0.195 分，区间 [−0.540, +0.095]。种子 20261249 东座首次分歧落在第 83 步（从 0 计），B10 打四万，B11 打一筒，终局分别为 +36 和 0。下一项检查高分牌的进攻机会与防守扣分。
- [四川逐墙记录](sc-100/walls.jsonl)中 B11 减外部策略为 −0.185 分，区间 [−0.525, +0.160]。种子 20261278 北座换三张时，外部策略换六、八、九条，B11 换四、六、九筒。终局分别为 +14 和 −1。建议下一轮固定中后盘策略，单独检查换三张及定缺。
- 上述两盘特意选取最大退步，分差包含全部后续打法，不能归因于单一步骤。四川一盘可能既和牌又放铳，每项至多计一次。放铳损失只含点和及抢杠的实际支付。峰值含各盘其他座位决策，不含进程通信与网页展示。
- 先用独立的 4 墙检查轮座和结算，见[长沙 32 盘](cs-4/report.json)与[四川 32 盘](sc-4/report.json)。两档合计 1,664 盘，均完整，无非法响应或超时，无模型兜底。重复运行的每座得分、和牌及放铳标记和首次分歧一致，重跑不增加样本数。当前 500 ms 检查发生在决策返回后，超时会使该组失效，未做实时抢占。每组总时间在墙间及汇总时检查。
- 每份报告另有一盘独立示例，取外部项目的洗牌结果，按明局桌规重新发牌，未并入 100 墙统计。盲测按原记录推进，排除强制动作。档案只保留评测输出与源文件摘要，原始记录和权重留在本机。报告和逐墙文件的摘要用于发现损坏。

## 真实接入范围

**长沙**使用 [Mjlab 固定版本](https://github.com/gcwhust/Mjlab/tree/e33e43dd8a2825fe13fd3a4c5311e238b23e925d)的随机合法动作策略。种子 20261223 的源局两次生成均为 124 个相同事件。源引擎轮流发牌，庄家在起手检查时已拿 14 张。转换物理牌编号和发牌顺序后，首弃可核对，后续缺少明确的逐席响应，立即停止源局比对。未发现可直接加载的长沙成品权重。实际轮座测试为明局 B11 对 B10 的内部对照。[黄金岛回放说明](https://www.80166.com/guide/rule/embed_csmj.html)提到复制数据，但尚无获准的原始导出，网页不直接解析该平台的回放编号或录像。

**四川**使用 [mahjong_AI 固定版本](https://github.com/Adamchen566/mahjong_AI/tree/25c9d5a06ffaba87436e082acc274ab26257ce15)的 chuanma.onnx，SHA-256 为 `399a4539dae4737332d3c30dfb486628f2189789db6cede8c69d5af2b2074cee`。四个模型座位按源引擎生成种子 20261223 的对局，57 个动作、7 笔账，重放得到相同四席净分 [−1, −4, +3, +2]。源局换牌前庄家已有 14 张，明局为 13 张，且杠后取牌、可见副露和番型存在差异。未将其算作明局逐步裁判通过。重赛由明局 sc-v1 决定发牌、合法动作和结算。外部模型读取本人可见信息，换牌连续选三次，其余阶段按合法动作屏蔽。沿用明局公开杠组，未补入引擎未提供的他家自摸和牌张。外部模型的训练桌规与本次桌规有差异。

两个检出版本根目录均未找到明确的许可文件。未将其代码和权重纳入产品或提交内容，再分发和训练用途待另行核实。

## 单盘和批量输入

可在页面下载[长沙样例](../../fixtures/regional/cs.json)或[四川样例](../../fixtures/regional/sc.json)，直接「核验并盲测」。网页每次一盘，最大 64 KiB。批量用 JSONL，每行一盘。仅导入有权使用的脱敏记录，来源和授权由提供者声明，程序不能替代来源核实。

| 字段 | 含义 |
| --- | --- |
| rule、version | cs 与 cs-v1 或 sc 与 sc-v1。东为 0，按东南西北顺序 |
| origin、id、kind | 来源与匿名原盘号，类型 human、mixed、ai 或 simulation |
| authorized、split | true 和 development。禁止用本入口处理封存数据 |
| wall | 108 个整数，0–8 万，9–17 筒，18–26 条，每种四张。前 52 张依座位分成四组 13 张，随后从前摸，尾部按桌规补摸或留鸟 |
| moves | 每步四个响应。W、B、T 对应万筒条。不得根据缺失日志填写 PASS。服从明局裁判的合法集合 |
| scores、ledger | 终局四席净分、按时间排列的 [付款座、收款座、金额、原因] 数组。逐项匹配才显示结果 |

同批拒绝重复原盘和重复牌墙。不完整记录、规则不符或账本不符时停止，批量运行保留失败原因。现阶段跨批次和训练重叠仍须人工登记，不能据此认定独立封存。下一步需两种玩法各取得获准的真人源样本，先核 10 盘，再决定是否扩量。

```sh
python3 brain/lab/regional_exam.py build/external-eval/region_exam cs build/regional-reports/local-cs --records brain/fixtures/regional/cs.json
python3 brain/lab/regional_exam.py build/external-eval/region_exam sc build/regional-reports/local-sc --count 4
```

输出目录须为新目录。第二条命令默认比较 B11 与 B10。若要复核外部项目，在本机准备上述固定提交的干净工作树，使用 Python 3.12，NumPy 2.5.5，onnxruntime 1.32.0。首轮使用下列参数，4 墙组改用 `--count 4 --seed 20261001` 和单独目录。

```sh
build/external-env/bin/python brain/lab/regional_exam.py build/external-eval/region_exam cs build/regional-reports/cs-100 --upstream build/external-src/Mjlab --count 100
build/external-env/bin/python brain/lab/regional_exam.py build/external-eval/region_exam sc build/regional-reports/sc-100 --upstream build/external-src/mahjong_AI --reference ONNX --count 100
node brain/tests/regional_ui.cjs http://127.0.0.1:8766
```

浏览器测试需要 Playwright 和 Chromium，可用 CHROMIUM 指定本地可执行文件。已验证两种玩法、首处分歧、接管、还原、四座切换、有效导入、缺墙拒收及 390 像素宽布局。自动测试还覆盖暗手及未来牌序干扰、同版零分差、交换符号、缺座、超时和文件损坏。
