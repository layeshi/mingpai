# 复核 CS2

在 AI-glass 根目录操作。训练和对战均在本机 CPU 上运行，需要 CMake、C++17、Python 和 NumPy。归档环境使用 Apple M4 Pro、AppleClang 17、Python 3.12 与 NumPy 2.5.5。权重和选型参数已放在源码里，使用时无须训练环境。

## 直接打牌和复核

```sh
out=build/cs-v2-check
cmake -S brain -B "$out" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build "$out" --target regional_score region_exam cs_v2_test regional_test changsha_test --parallel 4
"$out/regional_score" cs-v2 9355 2 CS2 base
ctest --test-dir "$out" --output-on-failure -R '^(regional_test|changsha_test|cs_v2_policy|regional_training|regional_exam|live_table)$'
python3 brain/tests/test_regional_training.py "$out/regional_score" "$out/region_exam" RegionalTraining.test_cs2_profile_and_seat_parity
archive=$(mktemp -d)
git archive 12a54b8 brain | tar -x -C "$archive"
python3 "$archive/brain/lab/cs_v2/validate.py" "$PWD/$out"
```

示例的 2 副牌墙轮换四座，共输出 8 行。各列依次为墙号、座位、每盘净得分、是否和牌、是否放铳、放铳支出、是否大胡、杠分、查叫、未乘鸟的起手净收支、全部鸟分增量、是否多人和牌、本席及对手最慢单步微秒数。每盘净得分已经包含全部收支。用净分减起手和鸟分两列可复核训练中的去起手去鸟收益。

`validate.py` 默认校验归档训练依赖、冻结参数和逐盘表摘要，重算每墙四座、各座成绩与配对区间，然后用新构建重打每张表的前 8 面墙，核对除耗时外的所有列。这里从训练提交 `12a54b8` 读取冻结时的源码和清单，用当前构建的计分器复打。直接在后续工作区检查当时的文件摘要会遇到源码变更。换编译器或数学库时，浮点计算的细小差异可能影响接近并列的选择。

逐步裁判 `region_exam --table` 在 `cs-v2` 下可用 `@CS2`。完整牌谱接口 `external.exam.play(binary, "cs-v2", tiles, "CS2", seat)` 支持传入按摸牌先后排列的 108 张实体牌的牌种编号。旧现场牌桌中的 `cs` 保持旧版含义，不接受 CS2。

## 重做开发实验

在单独工作副本中使用全新的输出目录。以下流程会重写该副本的 `brain/lab/cs_v2/csGold.inc` 和 `selected.inc`。训练原始样本和编译缓存可在本机重新生成。每个阶段输出的文件与当前归档分开。

```sh
run=build/cs-v2-repeat
lab=brain/lab/cs_v2
cmake -S brain -B "$run" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build "$run" --parallel 4 --target cs_v2_collect regional_score
python3 "$lab/evaluate.py" "$run"
python3 "$lab/samples.py" "$run"
python3 "$lab/fit.py" "$run"
python3 "$lab/develop.py" "$run"
cmake --build "$run" --parallel 4 --target regional_score cs_v2_test
python3 "$lab/develop.py" "$run" --build "$run"
cmake --build "$run" --parallel 4 --target regional_score region_exam cs_v2_test
"$run/cs_v2_test" "$run/network/parity.raw"
```

用 `network/fit.json`、`selection.json` 和归档对比。逐盘耗时、运行秒数和构建摘要可能变化。已公布的测试墙仅供复核，继续调参后的新模型应另选独立测试墙。
