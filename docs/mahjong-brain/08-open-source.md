# 08　开源技术复用清单

[返回总览](README.md) · 对应 Q3、Q12–Q18、Q35 · [原始调研与来源](../../.scratch/mahjong-brain/research/open-source-mahjong.md)

本表记录本次核查版本及候选用途。复用决策按代码、权重、训练数据、比赛牌谱和第三方依赖逐项作出。仓库许可证标记不能代替某个模型或某批数据的使用条件。P2 选用 PyMahjongGB 内的 C++ 算番和向听源码。实际清单、文件摘要与许可见[首批依赖](../../brain/vendor/README.md)。

| 来源 | 已见标记或材料 | 明局用途与接入前检查 |
| --- | --- | --- |
| [国标算法库](https://github.com/summerinsects/mahjong-algorithm/tree/44a178af08bf11f82a8993fddbe2fe8876ddd8f3) · [安卓 JNI](https://github.com/summerinsects/ChineseOfficialMahjongHelper-Android/blob/570d7dc0dcf6bde21aaf2c9bee6d92f4b57c88d3/app/src/main/cpp/native-lib.cpp) | 两仓 MIT | 核对算番、向听、弃牌枚举及手机调用。用非同源判例检查绝张、起和门槛与跨调用一致性 |
| [北大裁判](https://github.com/ailab-pku/Chinese-Standard-Mahjong/blob/5e818212d833a74f0ed1f4e6fb24c5b533a48ef9/judge/main.cpp) · [PyMahjongGB](https://github.com/ailab-pku/PyMahjongGB/tree/bb404f3f3480c2569e14d54043ad06e366e128df) | Python 算番库 MIT，裁判仓不同目录分别核对 | 用作比赛规则参考和回放对照，裁判代码的使用范围单独确认 |
| [kdens3 权重和推理](https://huggingface.co/Dannibal/ijcai-mahjong-ckpts-2026/tree/6964d80b9f8a6670dda44f14b664c61112f61009/champion) · [作者说明](https://suuttt.github.io/projects/2026-08-08-kdens3-method/) | 模型卡标 MIT，三份 NPZ、特征和前向计算。调研时原训练仓链接返回 404 | 电脑强对手候选、单模型对照。补齐协议和算番依赖，检查 235 动作映射与罕见分支。不能直接套用到地方麻将 |
| [决赛样例](https://huggingface.co/datasets/Dannibal/mcr-final2026-testset/tree/6477e6266dd47da1d406c973783f53c233da166e) · [使用说明](https://huggingface.co/datasets/Dannibal/mcr-final2026-testset/blob/main/LICENSE) | 竞赛牌谱单独说明研究与工程用途 | 有 12,288 盘记录及其中精选的 221 盘。用于协议和裁判回归。已研究过的案例不得充当新封存证据 |
| [Aleo](https://github.com/KiddoZhu/Aleo/tree/9ab737fb0e58fee94bb6f6bd37236d594f54cf0f) | Apache-2.0，lib 为 MIT | 研究成牌路线搜索。含花牌旧制与复式规则有差异，复核概率计算中的类型处理 |
| [LegendXct](https://github.com/LegendXct/Chinese-Standard-Mahjong-AI/tree/4f745c03d044c45cb79b706fd53c721f68450f3f) · [Amy22707](https://github.com/Amy22707/Chinese-Standard-Mahjong) | 两仓 MIT，本次未找到对应参赛权重 | 借鉴固定对手、同墙对照、风险预测与消融试验。作者实验不足以证明明局会获得相同收益 |
| [复式环境](https://github.com/ccr-cheng/botzone-mahjong-environment/tree/95cf2bc390d0ac09e5eeefc062807f3f2f4e1929) · [FastEval](https://github.com/Z863058/MahjongGB-FastEval/tree/f63d9d42c20105438a9165765f25ff0530871ac0) | 两仓 MIT | 电脑训练与快速评测参考。检查规则与正式裁判差异，FastEval 算番仍调用 Python |
| [Mars-Dingdang](https://github.com/Mars-Dingdang/Botzone-Chinese-Standard-Mahjong/tree/583615ab715e732f39ac830351c4bbd8af1f0d8b/artifacts) | 有模型文件，根目录未见明确许可证 | 暂不随产品分发。只确认文件存在，未加载或验证牌力 |
| [Mortal](https://github.com/Equim-chan/Mortal/tree/0cff2b52982be5b1163aa9a62fb01f03ce91e0d2) · [tenhou-python-bot](https://github.com/MahjongRepository/tenhou-python-bot/tree/112b08faab08ee862813de06cb5acc5db1c4feb0) | 日麻代码，分别为 AGPL-3.0 系列、MIT | 参考搜索分配和防守逻辑。先核对规则、许可与运行边界，不把日麻权重当作国标对手成绩 |

## 证据可支持的结论

[公开比赛结果](https://botzone.org.cn/static/gamecontest2026a_cn.html#result)与[归档牌谱](../../.scratch/mahjong-brain/research/kdens3-first-discard.csv)对应摸鱼队 kdens3。筛除首次正常摸牌前已发生吃碰的 27 盘后，194 盘对应 124 个不同输入。集成策略复现 124 个首弃，三个单模型分别复现 117、117、120 个。模型前向的数值警告已用双精度复核首选动作。[复核脚本](../../.scratch/mahjong-brain/research/check_first_discard.py)读取公开文件的固定版本。

三个压缩权重合计约 79.69 MB，超过单玩法 50 MB 目标。单模型约 26.56 MB，只满足权重文件这一项初筛条件，还需核算实际安装内容。Mac 上的前向耗时不能作为安卓验收证据。首弃一致未覆盖吃碰杠、和牌、过牌、整盘收益或真人对局。

## 复用登记

每项留存项目地址、定位到版本的文件名、摘要、上游依赖、许可原文位置、署名要求、拟使用范围、实际改动、验证样本及替代方案。涉及模型训练、蒸馏、再发布时分别记录适用条件。证据不足的条目先隔离在研究环境，产品以已验证的自研或替代方案交付。
