# 10　明局研发任务清单

[返回总览](README.md) · [分阶段交付](09-roadmap.md) · [需求规格](../../.scratch/mahjong-brain/spec.md) · [状态说明](../agents/triage-labels.md)

共 55 项。每项在本地 `.scratch/mahjong-brain/issues/` 独立维护。编号用于定位，按前置任务及实际可用输入安排工作。本文列出初始分工，各任务首行 `Status:` 表示分工标签。开发交付与验收以任务末尾 `Comments` 里的记录为准。

## 当前方向

[长沙与四川实战评测任务](../../.scratch/brain-external-eval/spec.md)是下一轮工作入口。原国标研发条目保留作历史记录，不再开展国标优化。

## 当前交付

2026-12-22 已完成 01–18 的工程开发与验证。[验收记录](../../brain/evidence/README.md)包含复式国标 M1、安卓模拟器验证和电脑竞技场。19–41 的[开发交付与验收边界](../../brain/evidence/p4-p7/README.md)覆盖 P4–P7。27、31 的标准真机测量和 35 的新用户签收待实测，正式牌力另验。

2026-12-23 [第二轮开发记录](../../brain/evidence/round2/README.md)覆盖 55 攻守试验、47 研究台扩展、42–44 五行视觉原型和 48 九类合成题库。实拍、眼镜、正式牌力和真机长测仍待验证。

## 初始工作顺序

最先处理 [01 定义规则版本与玩家视角的数据契约](../../.scratch/mahjong-brain/issues/01-contracts.md) 和 [02 打通电脑与安卓的 C++ 最小构建](../../.scratch/mahjong-brain/issues/02-shared-build.md)，再用 [03 验证 Kotlin 和 JNI 传递牌局数据](../../.scratch/mahjong-brain/issues/03-jni-roundtrip.md) 验证安卓联通。[04 核对首批开源组件与数据使用范围](../../.scratch/mahjong-brain/issues/04-reuse-inventory.md) 可与核心工作并行。视觉侧先做 [42 制定视觉与记牌的独立样本方案](../../.scratch/mahjong-brain/issues/42-vision-protocol.md)，无需购买眼镜或采集真人影像。

- 有前置的工程任务初始列为 `needs-triage`，前置交付后核对输入即可转为 `ready-for-agent`。
- `ready-for-human` 标明需要真机、参与者或签收人配合，仍须查看前置条件。`needs-info` 标明待确定的规则、试验方案或授权。
- 讨论、实际交付路径、复现命令、测试结果和未解决问题按时间追加到各任务的 `## Comments`。单次实验授权不能沿用到后续训练。
- 分支按交付范围验收。手机端内部体验检查用 [35 签收首个安卓内部体验包](../../.scratch/mahjong-brain/issues/35-internal-trial.md)，地方版增加对应规则和策略证据，眼镜版增加 [46 复验视觉、决策和眼镜并发](../../.scratch/mahjong-brain/issues/46-integrated-load.md)，正式牌力按 [54 汇总分玩法验收与版本回退](../../.scratch/mahjong-brain/issues/54-release-review.md) 汇总。

## P0　共享核心与工程基础

| 任务 | 前置编号 | 初始状态 | 交付物 |
| --- | --- | --- | --- |
| [01 定义规则版本与玩家视角的数据契约](../../.scratch/mahjong-brain/issues/01-contracts.md) | 无 | `ready-for-agent` | 字段表、正反样例与校验报告 |
| [02 打通电脑与安卓的 C++ 最小构建](../../.scratch/mahjong-brain/issues/02-shared-build.md) | 无 | `ready-for-agent` | 构建说明、版本清单和构建日志 |
| [03 验证 Kotlin 和 JNI 传递牌局数据](../../.scratch/mahjong-brain/issues/03-jni-roundtrip.md) | 01、02 | `needs-triage` | 双端对照表及取消测试 |
| [04 核对首批开源组件与数据使用范围](../../.scratch/mahjong-brain/issues/04-reuse-inventory.md) | 无 | `ready-for-agent` | 分项清单和缺口记录 |

## P1　基础牌理和独立判例

| 任务 | 前置编号 | 初始状态 | 交付物 |
| --- | --- | --- | --- |
| [05 实现手牌和可见牌计数](../../.scratch/mahjong-brain/issues/05-hand-state.md) | 01、02 | `needs-triage` | 核心计数模块与守恒测试 |
| [06 实现基础和牌、向听数与进张枚举](../../.scratch/mahjong-brain/issues/06-efficiency.md) | 05 | `needs-triage` | 牌效接口与边界用例 |
| [07 建立独立牌理判例和双端回归](../../.scratch/mahjong-brain/issues/07-independent-cases.md) | 03、06 | `needs-triage` | 标注来源的判例集及差异报告 |
| [08 建立题库目录和数据隔离检查](../../.scratch/mahjong-brain/issues/08-corpus-splits.md) | 01 | `needs-triage` | 题库规范、查重工具和污染反例 |

## P2　完整国标模拟器

| 任务 | 前置编号 | 初始状态 | 交付物 |
| --- | --- | --- | --- |
| [09 实现复式国标合法动作与响应优先级](../../.scratch/mahjong-brain/issues/09-mcr-actions.md) | 04、06 | `needs-triage` | 动作映射表、合法动作生成器和冲突测试 |
| [10 实现国标算番和结算核对](../../.scratch/mahjong-brain/issues/10-mcr-scoring.md) | 04、06 | `needs-triage` | 番种明细、付款记录与外部对照 |
| [11 实现完整四人国标模拟对局](../../.scratch/mahjong-brain/issues/11-four-player.md) | 09、10 | `needs-triage` | 可重放的和牌、荒牌和杠牌对局 |
| [12 隔离裁判、四家玩家和随机状态](../../.scratch/mahjong-brain/issues/12-player-isolation.md) | 11 | `needs-triage` | 可见字段清单与扰动测试报告 |
| [13 用外部牌谱重放核验 M1](../../.scratch/mahjong-brain/issues/13-replay-m1.md) | 07、08、12 | `needs-triage` | 裁判对比报告和 M1 证据目录 |

## P3　算法竞技场首期

| 任务 | 前置编号 | 初始状态 | 交付物 |
| --- | --- | --- | --- |
| [14 建立 B0、B1、B2 固定对手](../../.scratch/mahjong-brain/issues/14-base-opponents.md) | 12 | `needs-triage` | 对手快照和完整对局样本 |
| [15 实现四座轮换和同墙配对](../../.scratch/mahjong-brain/issues/15-paired-arena.md) | 14 | `needs-triage` | 实验清单、配对运行器及核对样例 |
| [16 实现按牌墙汇总与不确定性报告](../../.scratch/mahjong-brain/issues/16-paired-statistics.md) | 15 | `needs-triage` | 统计模块与人工可核算报告 |
| [17 交付电脑研究平台首期](../../.scratch/mahjong-brain/issues/17-research-ui.md) | 16 | `needs-triage` | 可运行研究界面与端到端演示 |
| [18 建立正式评测完整性检查](../../.scratch/mahjong-brain/issues/18-integrity.md) | 08、12、16 | `needs-triage` | 完整性报告与故障用例 |

## P4　模型复现与增强验证

| 任务 | 前置编号 | 初始状态 | 交付物 |
| --- | --- | --- | --- |
| [19 恢复国标公开模型并复验首弃](../../.scratch/mahjong-brain/issues/19-model-parity.md) | 04、08 | `needs-triage` | 环境清单、逐例差异和复现报告 |
| [20 把国标策略接入完整模拟对局](../../.scratch/mahjong-brain/issues/20-full-policy.md) | 13、14、19 | `needs-triage` | 可固定版本的 B5 候选及回放 |
| [21 比较国标单模型、集成与 B2](../../.scratch/mahjong-brain/issues/21-mcr-baseline.md) | 18、20 | `needs-triage` | 初步对战报告和候选快照 |
| [22 验证对手行为、风险和损失估计](../../.scratch/mahjong-brain/issues/22-opponent-analysis.md) | 08、20 | `needs-triage` | 风险模块、校准表与开关对照 |
| [23 比较快速评价、有限搜索和概率模拟](../../.scratch/mahjong-brain/issues/23-search-budget.md) | 21、22 | `needs-triage` | 对照配置、搜索轨迹与消融报告 |
| [24 建立自主训练与候选导出流程](../../.scratch/mahjong-brain/issues/24-training-workflow.md) | 08、14 | `needs-triage` | 可复现实验配置、最小测试与模型清单 |
| [25 实现预算限制、暂停恢复与版本保存](../../.scratch/mahjong-brain/issues/25-experiment-control.md) | 16、24 | `needs-triage` | 实验管理流程、资源账本与失败记录 |
| [26 建立 B3、B4 独立策略及 B6 历史快照](../../.scratch/mahjong-brain/issues/26-advanced-baselines.md) | 14、22、23 | `needs-triage` | 基准对手清单、混合阵容及快照恢复样例 |

## P5　安卓适配与真机

| 任务 | 前置编号 | 初始状态 | 交付物 |
| --- | --- | --- | --- |
| [27 确定基准机和测试负载](../../.scratch/mahjong-brain/issues/27-device-profile.md) | 03 | `ready-for-human` | 设备卡、负载脚本与测量口径 |
| [28 筛选轻量模型和安卓推理框架](../../.scratch/mahjong-brain/issues/28-model-export.md) | 03、19、21 | `needs-triage` | 候选矩阵、设备记录和选型依据 |
| [29 接入限时决策与提前计算](../../.scratch/mahjong-brain/issues/29-mobile-runtime.md) | 12、28 | `needs-triage` | 离线推理入口、取消和缓存失效记录 |
| [30 实现按负载分级降载](../../.scratch/mahjong-brain/issues/30-degradation.md) | 29 | `needs-triage` | 降级测试、恢复行为及分档策略版本 |
| [31 运行标准机性能与持续负载验收](../../.scratch/mahjong-brain/issues/31-mobile-benchmark.md) | 27、30 | `ready-for-human` | 对应应用构建与设备的原始曲线和报告 |

## P6　无摄像头训练应用

| 任务 | 前置编号 | 初始状态 | 交付物 |
| --- | --- | --- | --- |
| [32 交付无需相机的单手练习](../../.scratch/mahjong-brain/issues/32-manual-practice.md) | 07、29 | `needs-triage` | 安卓练习流程与新手路径测试 |
| [33 实现一人对三名 AI 的模拟对局](../../.scratch/mahjong-brain/issues/33-practice-game.md) | 13、14、29 | `needs-triage` | 可完成整盘的手机包和复现记录 |
| [34 实现逐步复盘与不同策略比较](../../.scratch/mahjong-brain/issues/34-lesson-replay.md) | 32、33 | `needs-triage` | 复盘入口、示例报告与删除验证 |
| [35 签收首个安卓内部体验包](../../.scratch/mahjong-brain/issues/35-internal-trial.md) | 31、34 | `ready-for-human` | 内部体验包、操作说明与分项签收 |

## P7　长沙与四川

| 任务 | 前置编号 | 初始状态 | 交付物 |
| --- | --- | --- | --- |
| [36 确定长沙首个规则版本](../../.scratch/mahjong-brain/issues/36-changsha-profile.md) | 21 | `needs-info` | 长沙规则版本和裁判样例 |
| [37 实现长沙规则包](../../.scratch/mahjong-brain/issues/37-changsha-engine.md) | 36 | `needs-triage` | 长沙规则包、跨端判例和分差账本 |
| [38 建立长沙独立基线并接入训练版](../../.scratch/mahjong-brain/issues/38-changsha-policy.md) | 24、32、33、37 | `needs-triage` | 长沙训练入口、独立对手与验收报告 |
| [39 确定四川血战到底首个规则版本](../../.scratch/mahjong-brain/issues/39-sichuan-profile.md) | 37 | `needs-info` | 四川规则版本和裁判样例 |
| [40 实现四川血战到底规则包](../../.scratch/mahjong-brain/issues/40-sichuan-engine.md) | 39 | `needs-triage` | 四川规则包与多人和牌回放 |
| [41 建立四川策略并验证多玩法切换](../../.scratch/mahjong-brain/issues/41-sichuan-policy.md) | 38、40 | `needs-triage` | 三玩法对照表、四川训练版和退步记录 |

## P8　视觉与眼镜

| 任务 | 前置编号 | 初始状态 | 交付物 |
| --- | --- | --- | --- |
| [42 制定视觉与记牌的独立样本方案](../../.scratch/mahjong-brain/issues/42-vision-protocol.md) | 无 | `ready-for-agent` | 采样脚本、独立标注规范与授权模板 |
| [43 接入手机与录像的牌面观测](../../.scratch/mahjong-brain/issues/43-vision-input.md) | 05、08、42 | `needs-triage` | 可替换的输入适配器和失败样本目录 |
| [44 将连续观测转换为可撤销事件](../../.scratch/mahjong-brain/issues/44-event-recovery.md) | 32、43 | `needs-triage` | 连续事件对照表与纠错回放 |
| [45 验证雷鸟 X3 Pro 双端采集与显示](../../.scratch/mahjong-brain/issues/45-glasses-link.md) | 42 | `ready-for-human` | 设备记录、真实链路证据和未支持条件 |
| [46 复验视觉、决策和眼镜并发](../../.scratch/mahjong-brain/issues/46-integrated-load.md) | 31、44、45 | `ready-for-human` | 分段时延、并发曲线与完整整机报告 |

## P9　验收和持续研究

| 任务 | 前置编号 | 初始状态 | 交付物 |
| --- | --- | --- | --- |
| [47 扩展研究平台的版本和失误分析](../../.scratch/mahjong-brain/issues/47-research-tools.md) | 17、25 | `needs-triage` | 研究平台扩展版和操作回放 |
| [48 分批建设并核验九类专项题库](../../.scratch/mahjong-brain/issues/48-benchmark-bank.md) | 08、13、18 | `needs-triage` | 九类题库清单、批次报告与剩余缺口 |
| [49 固定正式算法评测方案](../../.scratch/mahjong-brain/issues/49-freeze-protocol.md) | 18、27、对应玩法的 38 或 41 | `needs-info` | 冻结的对战方案、样本清单和授权记录 |
| [50 验证手机交付策略的机器人对战能力](../../.scratch/mahjong-brain/issues/50-device-strength.md) | 31、49 | `ready-for-human` | M2 评测记录与未通过原因 |
| [51 冻结真人分组、同意与统计方案](../../.scratch/mahjong-brain/issues/51-human-protocol.md) | 35、49 | `needs-info` | 分组依据、脱敏同意流程和正式评测方案 |
| [52 组织 H2、H3 真人直接对战](../../.scratch/mahjong-brain/issues/52-human-comparison.md) | 35、50、51 | `ready-for-human` | 脱敏真人评测报告和里程碑证据 |
| [53 验收解释真实性与学习效果](../../.scratch/mahjong-brain/issues/53-teaching-trial.md) | 08、34 | `ready-for-human` | 教学签收表、分组结果与问题复现 |
| [54 汇总分玩法验收与版本回退](../../.scratch/mahjong-brain/issues/54-release-review.md) | 18、22、25、52、53 | `ready-for-human` | 分项结论、版本比较、已知限制与回退记录 |
| [55 按单次授权开展候选策略优化](../../.scratch/mahjong-brain/issues/55-optimization-run.md) | 25、31、对应玩法的 38 或 41 | `needs-info` | 实验授权记录、资源消耗、候选版本和比较报告 |
