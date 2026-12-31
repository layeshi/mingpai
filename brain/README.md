# 明局 · 规则核心、算法竞技场与安卓练习

[P4–P7 练习与复现](evidence/p4-p7/README.md) · [P0–P3 验收记录](evidence/README.md) · [总体设计](../docs/mahjong-brain/README.md) · [第三方文件清单](vendor/README.md)

`basic-v1` 计算门清常规形牌效，`mcr-v1` 支持无花复式国标。共享核心由 C++17 实现，研究台用 Python 标准库和本地网页，不需要网络服务或模型。

## 长沙训练桌规

新训练对局默认使用 [cs-v2 长沙麻将训练规则](../docs/mahjong-brain/12-changsha-training-rules.md)，参考[黄金岛官方说明](https://www.80166.com/guide/rule/csmj.html)。`regional_score` 的 `cs` 与 `cs-v2` 等价。复核 B12 至 B15 的历史成绩时显式指定 `cs-v1`。桌面竞技场新开桌默认选 `cs-v2`，首席、提示及新版牌谱复盘用 CS2。旧牌谱、原有长沙 v1 和四川的桌规与策略保持原样。安卓练习可在「长沙经典」下切换至「长沙 v2 · CS2」，初次选择长沙仍进入 v1。策略编号不代表已在新版重新训练或验收。

[CS2](evidence/cs-v2/README.md) 是在新版牌墙上训练的长沙策略，保留 762 的普通弃牌，学习吃碰、普通接和、杠与海底选择。[训练、复测和归档核查命令](evidence/cs-v2/reproduce.md)可在项目根目录运行。以下命令使用已导出的权重。

```sh
cmake -S brain -B build/cs-v2 -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/cs-v2 --target regional_score region_exam changsha_test --parallel 4
build/cs-v2/changsha_test
build/cs-v2/regional_score cs-v2 9090 1 CS2 base
build/cs-v2/regional_score cs-v2 9090 1 B14 base
```

每盘净分含起手胡和全部扎鸟。训练输出的 `show` 只记起手胡未乘鸟的净收支，`birds` 汇总每笔支付的鸟分增量，含起手胡。不能用收款金额反推大胡。不同规则的样本、评分表和模型成绩应分开保存。

## 在项目根目录运行

需要 CMake 3.18 及以上、C++17 编译器和 Python 3。使用独立构建目录，避免覆盖概念片素材。

```sh
out="$(mktemp -d)"
cmake -S brain -B "$out" -DCMAKE_BUILD_TYPE=Release
cmake --build "$out" --parallel 3
ctest --test-dir "$out" --output-on-failure
"$out/mingju_check" < brain/fixtures/concept.view
```

[概念牌例](fixtures/concept.view)首行结果为 `best E shanten=0 unseen=8 b3=4 b6=4`。在基础玩法下打东风，形状听三条、六条，分别有四张未见。此结果不代表国标能和三条，也未估计真实胜率。`best` 包含全部牌效并列第一的选择，其后为 `also`。先比向听数，再比能降低向听数的未见张数。未见为零的牌单列但不增加总数。已和牌返回 `win`。

## 玩家快照契约

接口 `mingju::analyze` 和 `mingju.Brain.analyze` 读取同一种纯文本快照。每次完整传入一位玩家的已知信息，输入上限 16 KiB。没有裁判手牌、牌墙顺序或随机种子字段。示例牌例从[原概念片](../src/tabledata.py)提取，每家内部次序来自原始数据，四家交错顺序用于演示。

| 行 | 格式 | 说明 |
| --- | --- | --- |
| 首行 | `规则 盘号 局面版本 请求号 本人座位 阶段 定缺` | 三个正整数标识版本，座位 0–3。阶段 draw 为摸牌前，discard 为应弃牌。定缺 w/p/b 仅用于 sc-v1，其他填 - |
| 手牌 | `hand w1 w2 ...` | 本人当前快照，按阶段分别 13 或 14 张。w/p/b 为万筒条，E/S/W/N/R/G/H 为东南西北中发白 |
| 可选公开弃牌 | `事件号 座位 out 牌` | 序号为盘内正整数。相同编号与内容的重发去重，冲突及倒序拒绝 |
| 可选公开副露 | `事件号 座位 chi或pon或kong 弃牌事件号 新公开的牌…` | 仅支持他家吃、碰及明杠的计数。被取走的弃牌已见，只增加新亮出的两张或三张 |

输入以换行分隔，字段以空格分隔。手牌已经是当前值，历史公开事件只用于可见牌计数。来源为调用方已确认的本地快照，手牌仅本人可见，后续事件为公开。输入 `?` 表示未确认的牌面或定缺，返回 `confirm`。撤销和纠错时由调用方恢复先前数据，递增局面版本并重送。调用方须在换盘及状态变化时取消旧请求。当前阶段不检查整盘行动顺序或副露是否满足完整地方规则。

- `error` 表示输入非法，命令行退出码为 1。第五张同牌、非法引用、重复取用和未知动作均属于错误。
- `unsupported` 表示当前基础引擎未支持该玩法。`cs-v1`、[`sc-v1`](fixtures/sichuan.view) 已支持门清练习与按合法弃牌列出的未见听口，见[桌规](../docs/mahjong-brain/11-practice.md)。
- `confirm` 及 `unsupported` 均无具体弃牌建议。客户端应检查结果类型，不能把退出码 0 一律视为有可用策略。

## 国标普通中盘试弃

14 张快照末张视为本次摸牌。国标快照在首行最后加圈风编号 0–3（东南西北）。缺少时返回 `confirm wind`。限本人门清且无杠后、抢杠、海底等附加状态。输出普通中盘当下可形成和牌形状且仍有未见牌的结果，分别给出点和、自摸番数和是否满 8 番。完整事件裁判见下文。

```sh
sed '1s/basic-v1/mcr-v1/;1s/$/ 0/' brain/fixtures/concept.view | "$out/mingju_check"
```

## 双端入口

本机 JVM 验证需要 JDK 和 Kotlin 编译器。可用 PATH 中的 kotlinc，或把 KOTLIN_LIB 指向本地 Gradle 发行版中含编译器和标准库的 lib 目录。

```sh
export JAVA_HOME="$(/usr/libexec/java_home)"
cmake -S brain -B "$out" -DMINGJU_DESKTOP_JNI=ON
cmake --build "$out" --parallel 3
sh brain/tests/check_jni.sh "$out"
```

Android NDK 准备好后，用下列命令生成 ARM64 原生库。`ANDROID_NDK_HOME` 指向 NDK 根目录。Kotlin 调用方见 [Brain.kt](kotlin/Brain.kt)，传入同一串行界面执行器。旧版快照接口只取消交付。训练应用使用 [Runtime](mobile/Runtime.kt) 管理时限和失效，深度计算在搜索循环或网络层间检查截止。

```sh
cmake -S brain -B "$out/android" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-31
cmake --build "$out/android" --target mingju --parallel 3
```

目标产物为 `$out/android/libmingju.so`。完整应用使用 [mobile/build.sh](mobile/build.sh) 另行构建。

[安卓对照脚本](tests/android.sh)需要上述开启 JNI 的桌面构建、`ANDROID_NDK_HOME`、`KOTLIN_LIB`、`D8`（Android Build Tools 中 d8 的路径）及 PATH 内的 adb。通过 `ANDROID_SERIAL` 选择 API 31 及以上 ARM64 安卓设备或模拟器。

```sh
sh brain/tests/android.sh "$out"
```

可加 `build-only` 只生成设备测试文件。脚本使用 `app_process` 调用 Kotlin，不安装应用，只在设备的随机临时目录传入测试文件，结束时清理。测试集由固定种子和手工样例生成，完整输入和预期在 `$out/android/views.tsv`，首处分歧会显示样例号、输入、预期和实际输出。对照表与结果见[报告](evidence/README.md)。

## 四人裁判与动作

[Table](include/mcr.hpp) 只接受四段共 136 张的合法牌墙和圈风。每席从自己 34 张的末端取 13 张，东家先摸。以 `view(s)` 生成独立值副本。每次 `advance` 接收四份响应，校验全部合法后一次性推进，终局只能读取结果。单盘从零分开始，没有跨盘学习。

| 时点 | 玩家请求 | 可响应动作 |
| --- | --- | --- |
| INIT、DEAL | 座位与圈风、本人起手牌 | PASS |
| DRAW | 本人收到 2 和牌码，他家只收到摸牌通知 | 本人 PLAY 牌、GANG 牌、BUGANG 牌、HU，其余 PASS |
| PLAY、CHI、PENG | 出牌者和弃牌，吃牌另含顺子中张 | 下家 CHI 中张 弃牌，任一他家 PENG 弃牌、GANG、HU 或 PASS |
| GANG、BUGANG | 杠牌通知，补杠另含牌码 | 补杠时他家可 HU，否则 PASS，未被抢杠则原家补摸 |
| HU、HUANG | 终局 | 分席记账，荒牌全零 |

响应优先级依次为和、碰或杠、吃、过。多人和取从出牌者往下最近的一位。下家牌墙为空时不能吃碰杠，无补牌也不能杠。万、筒、条、风、箭分别为 W、B、T、F、J 加从 1 起算的编号，与快照 w、p、b、ESWN、RGH 对照。弃牌由吃碰杠取走时只计一次。每家付基础 8 分，另由放铳者付番数，自摸则各家另付番数。

## 研究台与记录

```sh
python3 brain/arena/server.py --binary "$out/mingju_match"
```

[人声报牌](arena/web/voices/README.md)使用普通话、长沙话和四川话各一套男声、一套女声。用单独的 `--store` 启动服务后，可运行 `node brain/tests/table_audio_ui.cjs http://127.0.0.1:8765` 检查真实浏览器解码、播报时机与失败恢复。测试会新开一场对战。

[竞技场首页](http://127.0.0.1:8765)提供长沙和四川的同桌对战。默认在 `mingju_match` 同目录查找 `region_exam`，也可用 `--regional-binary build/cs2-live/region_exam` 单独升级地方裁判，保留配对实验程序和原 `--store`。每次推进由裁判根据已提交动作恢复牌桌并裁决当前请求。结算前，人机局的网页只收到本人手牌和公开信息。牌桌暂停、关闭页面或等待真人选择时均不请求下一步。历史存于 `--store` 下的 `tables.sqlite`。指定种子沿用地方评测的洗牌办法，第 n 盘使用起始种子加 n − 1，座次可逐盘顺移。自己打牌时，只有整场完成后才显示自动生成的种子。

现场裁判 `region_exam --table` 的 `cs` 保持旧版含义，新版用 `cs-v2`。牌谱以 `rule=cs` 配合 `version=cs-v1` 或 `version=cs-v2` 区分两版。虚拟摄影台和计分器的新局参数 `cs` 指向新版，复现旧局请显式选择 `cs-v1`。详见[切换记录](evidence/cs-v2/defaults/README.md)。

在[配对评测](http://127.0.0.1:8765/research.html)选择两个版本，固定三名对手，用 1–100 副牌墙试验。四座轮换每墙 8 盘，全排列每墙 48 盘。只监听本机。运行时逐盘保存，暂停在当前盘结束后生效。恢复前检查程序摘要和配对清单。中断的单盘记失败，重新发起会保留旧记录并关联原实验。

- B0 在合法动作中随机选择。B1 优先和牌，按对子、同牌、相邻、隔张和已有面子计分。B2 优先和牌，再比较结构向听、改良牌未见数、连接分。向听比较覆盖常规形、门清七对和十三幺，策略没有估计真实和牌概率。其他特殊和型仍由裁判算番。各席每步独用固定随机输入，并列按该输入决胜。
- 实验的 `plan.json` 固定规则、种子、基准版本、预算、停止条件和每盘座次。洗牌与四个策略随机源分开。每座两版本共享牌墙和席位种子。按墙平均候选减对照的分差，整墙重采样 2,000 次，固定种子 17。少于两副完整牌墙不显示区间。
- `build/experiments/<编号>/` 中每盘用 `<盘号>.attempt` 预登记，`.json` 记录摘要或错误，`.z` 是 zlib 压缩的完整 JSON。盘号从 0 起，`frames[].step` 是该盘局面版本和请求序号，界面从 1 显示。所有事件来源为本地模拟裁判、均已确认。原始牌墙、真实摸牌和终局账本仅用于裁判复核。每个 `players[s]` 只记录该席请求、手牌、副露、合法动作、响应、依据和微秒耗时，公开历史按该席的请求流重建。策略只收到 [View](include/mcr.hpp) 的当时信息。假设分支重新发起独立计算，不写入实验。
- `transitions.jsonl` 记录暂停和恢复。`audit.json` 给出完整性检查与影响范围。默认研发实验无训练集和留出对手。程序接口 `freeze` 可登记 `training_walls`（牌墙摘要）、`tuned_opponents` 和 `held_out`（版本编号）。检查依赖如实登记。单步超预算使实验无效，单盘进程上限 10 秒。手机端主动限时返回另见任务 29。
- 在已装 Playwright 与 Chromium 的环境，用单独的 `--store` 启动测试服务。运行 `node brain/tests/live_table_ui.cjs http://127.0.0.1:8765`，验证恢复默认、AI 观战、暂停恢复和三种桌规的人机对战。运行 `node brain/tests/arena_ui.cjs http://127.0.0.1:8765` 验证配对评测。前者会新建五场同桌对战，后者会新建两次研发实验。可用环境变量 `CHROMIUM` 指定可执行文件。完整外部回放命令见[验收记录](evidence/README.md)。
