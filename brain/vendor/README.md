# 首批依赖清单

| 内容 | 上游与版本 | 本地用途、许可与替代路径 |
| --- | --- | --- |
| 规则、向听与牌码 | [PyMahjongGB 的 MahjongGB/mahjong-algorithm](https://github.com/ailab-pku/PyMahjongGB/tree/bb404f3f3480c2569e14d54043ad06e366e128df/MahjongGB/mahjong-algorithm) | 拷贝下列清单中的原文件，算番、结构向听与进张编入核心。保留 [Jeff Wang 的 MIT 原文](mahjong/LICENSE)、各文件头和[外层许可](LICENSE.PyMahjongGB)。替换时先通过同一批比赛回放。 |
| 裁判协议 | [北大比赛裁判 main.cpp](https://github.com/ailab-pku/Chinese-Standard-Mahjong/blob/5e818212d833a74f0ed1f4e6fb24c5b533a48ef9/judge/main.cpp) | 只读参考。未纳入构建。使用明局独立状态机和外部判例。 |
| 牌谱 | [比赛数据与用途说明](https://huggingface.co/datasets/Dannibal/mcr-final2026-testset/tree/6477e6266dd47da1d406c973783f53c233da166e) | 仅本地工程回归。文件名与摘要见[验收报告](../evidence/README.md)。仓库只保留统计与自生成样本，无外部牌谱、选手权重及训练数据。离线日常测试使用自生成牌局。 |
| 模型 | [kdens3 champion](https://huggingface.co/Dannibal/ijcai-mahjong-ckpts-2026/tree/6964d80b9f8a6670dda44f14b664c61112f61009/champion) | 已接入研究适配器，权重和源码摘要见[复核脚本](../../.scratch/mahjong-brain/research/check_first_discard.py)。本机固定版本推理及格式转换，独立实现特征和前向。模型卡标 MIT，未另行确认训练与分发条件。APK 不含权重。 |

CMake 显式列源文件。未核对的子目录、示例程序、Python 扩展和模型均不自动打包。后续分发含规则库的二进制时须附上相关版权和许可原文。其他研究候选见[清单](../../docs/mahjong-brain/08-open-source.md)。

在仓库根目录执行 `shasum -a 256 -c brain/vendor/SHA256SUMS` 可核对文件。仅明局适配层转换牌码和三个听牌番名。
