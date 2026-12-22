# 明局 · P0/P1 基础牌理验证

本地可执行的第一段工程验证。只对 `basic-v1` 门清四组一对做手牌分析，输出向听数、有效进张和未见张数。未实现国标 8 番、特殊和型、地方玩法决策、完整四人裁判或神经网络。其他版本不会套用基础算法。参见[产品设计](../docs/mahjong-brain/README.md)。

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
- `unsupported` 表示当前基础引擎未支持该玩法。`mcr-v1`、`cs-v1`、[`sc-v1`](fixtures/sichuan.view) 只做有限输入校验，不能据此声明规则兼容。
- `confirm` 及 `unsupported` 均无具体弃牌建议。客户端应检查结果类型，不能把退出码 0 一律视为有可用策略。

## 双端入口

本机 JVM 验证需要 JDK 和 Kotlin 编译器。可用 PATH 中的 kotlinc，或把 KOTLIN_LIB 指向本地 Gradle 发行版中含编译器和标准库的 lib 目录。

```sh
export JAVA_HOME="$(/usr/libexec/java_home)"
cmake -S brain -B "$out" -DMINGJU_DESKTOP_JNI=ON
cmake --build "$out" --parallel 3
sh brain/tests/check_jni.sh "$out"
```

Android NDK 准备好后，用下列命令生成 ARM64 原生库。`ANDROID_NDK_HOME` 指向 NDK 根目录。Kotlin 调用方见 [Brain.kt](kotlin/Brain.kt)，传入同一串行界面执行器。取消会阻止旧结果显示，当前同步原生计算尚不支持中途抢占。

```sh
cmake -S brain -B "$out/android" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-31
cmake --build "$out/android" --target mingju --parallel 3
```

目标产物为 `$out/android/libmingju.so`。这是原生库构建入口，尚无安卓应用安装包。

## 证据与缺口

- 本地环境为 Mac ARM64、Apple Clang 17、CMake 3.31.6、JDK 21 与 Gradle 缓存中的 Kotlin 2.0.20。桌面命令行、动态库和 Kotlin/JNI 测试可重建。未找到可用的安卓 NDK，本次未验证 ARM64 安卓库或手机。
- C++ 以最多保留多少张现有牌计算常规向听数，每个目标牌型不得有第五张同牌。[独立对照](tests/test_views.py)按牌序逐张累计拼成完整目标还需的牌数。80 组 13 张与 12 组 14 张样例另加边界检查，共 121 次命令行调用。保留了一条数牌与字牌缓存冲突的回归案例。
- [JNI 测试](tests/BridgeTest.kt)对照七次原生输出，另检验换请求和关闭后旧回调失效。两条调用路径共用 C++，用于验证通信一致性。
- [题库登记](fixtures/corpus.json)中仅有一条开发回归牌例，未建封存题库。[元数据检查](tests/check_corpus.py)会检查原局、牌墙、同源变体、文件和父样本关联。它不负责识别内容相同但所有来源字段均错误的样本。
- 本阶段核心不打包第三方牌理库、权重或数据集。未来引入前按[复用清单](../docs/mahjong-brain/08-open-source.md)逐项复核。
