# 明局可以借鉴哪些开源麻将算法

2026 年 12 月 22 日核查。本文保留第三轮讨论前的调研证据。Q12–Q18 已在后续访谈确认，最终设计见[决策算法](../../../docs/mahjong-brain/03-decisions.md)。

**优先验证国标麻将规则引擎、公开策略模型和复式对战评测。** 已有比赛选手公布了能在电脑上复现部分决策的权重。现阶段最值得用真机回答的问题，是一个模型能节省多少开销，以及它与三个模型合用相比会损失多少牌力。

## 1. 首选参考模型

[大赛官方成绩](https://botzone.org.cn/static/gamecontest2026a_cn.html#result)列出 2026 年第六届国际麻将 AI 比赛算法赛道决赛第二阶段，海中队第一，摸鱼队（moyu）第二。[作者技术说明](https://suuttt.github.io/projects/2026-08-08-kdens3-method/)与[模型卡](https://huggingface.co/Dannibal/ijcai-mahjong-ckpts-2026/blob/main/MODEL_CARD.md)说明了 kdens3 的训练和部署方式。公开牌谱中的选手标识也是 `moyu/kdens3`。权重所在的目录名为 `champion`，排名以赛事公告为准。

作者用对局记录训练六个教师模型，再把教师的选择偏好教给三个学生模型。实战时，每个学生给合法动作分配概率，取三个概率分布的平均值，选择最高项。该参赛方案可以直接选牌，无需在每次出牌时模拟数千盘。它给出的是动作偏好，没有直接提供每个动作的预期净得分、和牌率或放铳概率。

| 已核实的资源 | 用于明局时的限制 |
| --- | --- |
| [三份权重和前向计算代码](https://huggingface.co/Dannibal/ijcai-mahjong-ckpts-2026/tree/6964d80b9f8a6670dda44f14b664c61112f61009/champion)，模型仓库标注 MIT | 训练仓库原链接本次返回 404。推理材料可获取，完整训练复现仍缺资料。特征文件还引用 agent 和 MahjongGB。 |
| [输入和动作编码](https://huggingface.co/Dannibal/ijcai-mahjong-ckpts-2026/blob/main/champion/feature.py)有 38 个特征平面、235 个动作位置 | 本次弃牌场景中，各家弃牌按牌种累计。可见张数相同而先后次序不同的牌局会得到相同输入。该接口也没有整场比分或跨盘个人模型，尚不能覆盖明局 L5 的全部目标。 |
| [配套算番调用](https://huggingface.co/Dannibal/ijcai-mahjong-ckpts-2026/blob/main/champion/feature.py#L371)用公开张数是否为 4 判断绝张 | 别家刚打出的牌已计入公开数，自摸牌没有计入。若之前已公开 3 张，自摸第 4 张时可能漏算和绝张。数据集作者记录了 20 个可能因此跌破 8 番的案例，问题出在传给算番器的条件。[案例与说明](https://huggingface.co/datasets/Dannibal/mcr-final2026-testset/blob/main/README.md#known-discrepancy-cases-judge-vs-cai-style-mahjonggb-replay-do-not-fix-them) |

## 2. 本次在 Mac 上验证了什么

### 复现比赛首弃

[决赛牌谱集](https://huggingface.co/datasets/Dannibal/mcr-final2026-testset)的说明列出 12,288 盘，内含精选的 221 盘边界案例。本次取这 221 盘，每盘最多取一次摸鱼队第一次正常摸牌后的弃牌，排除该时点前已有碰的 24 盘和已有吃的 3 盘。剩余 194 盘来自 56 组牌墙种子与圈风组合。按实际输入张量和弃牌掩码去重，得到 124 种不同输入。

只读取目标座位当时收到的请求，用本人手牌、风位及各家已公开弃牌构造输入。约束为从手中选一种牌打出，模型算完后再与记录的弃牌比较。没有把其他人暗牌、牌墙、赛果或记录的答案传入模型。没有检验是否应该和牌、吃碰杠或放弃行动。

| 策略 | 194 盘与记录一致 | 124 种输入与记录一致 | 去重后有差异 |
| --- | ---: | ---: | ---: |
| 单模型 s0 | 185 | 117 | 7 |
| 单模型 s1 | 185 | 117 | 7 |
| 单模型 s2 | 189 | 120 | 4 |
| 三模型平均 | 194 | 124 | 0 |

**一致率只衡量对原策略的复现程度。** 比较对象是参赛策略自己的历史选择。样本经过边界筛选，也有同墙轮座的相关性。单模型做出的不同选择可能更好、相当或更差。要判断牌力，应在另行留出的牌墙上换座对战，按牌墙分组估计得分差和不确定性。

### 概念片牌例

使用[项目手牌及 20 张弃牌](../../../src/tabledata.py)，假设东圈东位，四行弃牌从本人开始依次排列，均无副露。按手中 13 种不同可弃牌做选择，三个单模型均首选东风，合用后的东风动作概率为 95.38%。把每家弃牌的顺序分别反转，输入张量完全相同。这个数值不能解读为 95.38% 的胜率。

再把四家各自第一张弃牌替换为六条，其他条件保持不变。模型仍首选东风，动作概率为 95.30%。这时六条已全部公开，三条在[原例普通中盘的番数条件](../spec.md)下也不够 8 番。此实验不能断言打东风一定差，却足以说明教学端必须重新核对和牌条件和未见张数，不能根据动作概率编造理由。

### 文件大小与时延

设备为 Apple M4 Pro，Python 3.9.6、NumPy 2.0.2。使用公开 NumPy 前向计算代码，分别预热 4 次，再重复同一概念牌例 50 次，用最高 5% 分界处的第 48 个排序时长计 P95。计时覆盖已装载模型的前向计算、合法动作屏蔽、归一化与求均值，不含取帧、状态识别、编码、规则计算、加载、显示和长期发热。

| 方案 | 压缩权重 MB | 展开的 FP32 参数 MB | 中位时延 | P95 |
| --- | ---: | ---: | ---: | ---: |
| 单模型 s0 | 26.56 | 57.32 | 10.05 ms | 10.38 ms |
| 三模型依次计算 | 79.69 | 171.97 | 30.04 ms | 40.82 ms |

每个模型含 14,330,987 个参数。表中 MB 按十进制计，FP32 参数大小不含中间张量、图像、应用和解码器。**没有安卓性能或整机峰值内存实测。** 手机候选应在同机型、同输入、同解码与识别负载下测试单模型、集成模型和压缩模型。

### 核查和复验入口

- [逐盘结果 CSV](kdens3-first-discard.csv)保留全部 221 个公开对局编号，含跳过原因、座位、去重编号、实战弃牌和各模型输出。W、T、B 分别对应万、条、筒，F 与 J 对应风牌和箭牌。
- [核对脚本](check_first_discard.py)只读取归档样本，逐行核验 CSV。它只依赖 Python、NumPy 及下列固定版本文件。将[权重目录](https://huggingface.co/Dannibal/ijcai-mahjong-ckpts-2026/tree/6964d80b9f8a6670dda44f14b664c61112f61009/champion)中的三个 NPZ 和 numpy_resfused.py，以及[数据目录](https://huggingface.co/datasets/Dannibal/mcr-final2026-testset/tree/6477e6266dd47da1d406c973783f53c233da166e)中的 mcr_final2026_golden.jsonl 放在同一目录，在脚本目录运行 `python3 check_first_discard.py /path/to/files`。脚本先验证五个文件的摘要，再调用已核对版本的推理函数。
- 本机原版 NumPy 矩阵乘法出现除零、溢出和无效值警告。输出均为有限值，另以双精度滑动窗口卷积复算。124 种输入下，三个单模型和集成模型的首选动作均与原版一致。概念片原例三个模型动作概率的最大绝对差小于 0.00000005。随附脚本复核公开前向计算路径，双精度对照是本次另做的数值检查。仍应在目标安卓推理库上逐项对照。
- [数据集使用说明](https://huggingface.co/datasets/Dannibal/mcr-final2026-testset/blob/main/LICENSE)单独列明研究、工程核验和引用方式。项目目录只保留核查记录、脚本和对比表，没有打包第三方模型、原始牌谱或外部推理库。

## 3. 按用途选择代码

| 项目及源码 | 公开内容和许可证标记 | 适合借鉴的部分与风险 |
| --- | --- | --- |
| [国标麻将算法库](https://github.com/summerinsects/mahjong-algorithm)和[安卓 JNI 示例](https://github.com/summerinsects/ChineseOfficialMahjongHelper-Android/blob/570d7dc0dcf6bde21aaf2c9bee6d92f4b57c88d3/app/src/main/cpp/native-lib.cpp) | 两个仓库均为 MIT，C++ 算番、向听、有效进张，Java 调用原生函数 | 已有算番和枚举弃牌的手机接入参考。[北大比赛裁判](https://github.com/ailab-pku/Chinese-Standard-Mahjong/blob/master/judge/main.cpp)用于核对赛制和结算。多个算番封装有共同上游，需再对照实际裁判记录。 |
| [Aleo](https://github.com/KiddoZhu/Aleo/blob/9ab737fb0e58fee94bb6f6bd37236d594f54cf0f/bot.cpp) | Apache-2.0，lib 目录 MIT。C++ 搜索，无需训练权重 | 比较弃牌、吃碰杠和过牌，按成牌路线与余张估值。属于启发式搜索。使用[含花的 144 张定义](https://github.com/KiddoZhu/Aleo/blob/master/core.h#L12)且[概率代码](https://github.com/KiddoZhu/Aleo/blob/master/faan.cpp#L99)把整数数组按原字节复制到浮点数组，移植前需改造和验证。 |
| [LegendXct](https://github.com/LegendXct/Chinese-Standard-Mahjong-AI) | MIT，监督学习、PPO、混合对手和[同墙换座](https://github.com/LegendXct/Chinese-Standard-Mahjong-AI/blob/main/src/arena/duplicate.py)。未随仓库发布 M5 权重 | [作者的评测审计](https://github.com/LegendXct/Chinese-Standard-Mahjong-AI/blob/main/docs/arena_audit.md)未发现其强化学习方案在实际部署选牌方式下稳定优于监督模型。可借用其检查对手过于单一、策略差异过少的方法。 |
| [Amy22707](https://github.com/Amy22707/Chinese-Standard-Mahjong) | MIT，有[逐家风险估计与攻防重排](https://github.com/Amy22707/Chinese-Standard-Mahjong/blob/main/src/SL/__main__.py)，未找到发布权重 | 作者报告 1,000 副新牌墙上平均分差 +0.168，95% 区间为 −0.220 至 +0.550。区间含零，增益尚无定论。预测放铳更准与策略净得分更高应分别测试。 |
| [复式国标模拟器](https://github.com/ccr-cheng/botzone-mahjong-environment)和[FastEval](https://github.com/Z863058/MahjongGB-FastEval) | 两者标 MIT。前者提供 Python 环境及样例，后者提供 C++ 状态推进和四座镜像，算番仍依赖 Python MahjongGB | 适合电脑端训练及初筛。四座镜像与赛事的 24 种座次排列要分开记录。先核对裁判一致性，再使用批量跑分。 |
| [Mars-Dingdang](https://github.com/Mars-Dingdang/Botzone-Chinese-Standard-Mahjong/tree/main/artifacts) | 目录有模仿学习和 PPO 权重，项目根目录未见明确许可证 | 作者注明候选权重尚未完成最终对局筛选。本次只核实目录和文档，没有加载。暂不作为随产品分发的首选。 |
| [Mortal](https://github.com/Equim-chan/Mortal/blob/0cff2b52982be5b1163aa9a62fb01f03ce91e0d2/libriichi/src/algo/sp/calc.rs#L170)与[日麻规则型机器人](https://github.com/MahjongRepository/tenhou-python-bot/blob/112b08faab08ee862813de06cb5acc5db1c4feb0/project/game/ai/hand_builder.py) | 前者 AGPL-3.0，后者 MIT。日麻规则 | 可研究按向听数分配搜索量、二层进张、威胁判断和防守理由。国标须重新验证起和番数、危险度和各家摸牌机会。 |

以上许可证仅记录核查时的项目标记。引用代码、再发布权重和使用训练数据时须分别核对具体版本及其第三方文件。

## 4. 第三轮讨论前提出的建议

| 问题 | 依据本次调研建议调整的部分 |
| --- | --- |
| Q12 候选动作 | 先由国标规则列出合法选择，再让模型排序。给防守和高番路线保留比较机会。 |
| Q13–Q15 推演 | 先保留无需搜索的策略作对照。分别加上短程牌效搜索、对手推断和有限模拟，观察相同计算预算下的净得分变化。 |
| Q16 自我对战 | 先验证现成权重和监督模型。把自我对战用于评测，强化学习训练作为另一个有待验证的选项。 |
| Q17 教学解释 | 确定性规则说明番型、听牌和已见张数。只有额外计算并验证过的模型才报告放铳风险或预期得分。 |
| Q18 算法对照 | 电脑端保留集成模型，手机先比较单模型和轻量规则策略。对同墙换座的结果按牌墙统计，另留独立实桌测试和安卓长时负载测试。 |
