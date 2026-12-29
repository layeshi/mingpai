# 联合验证复算

完整原片、逐帧标注、模型训练数据、编译出的 B10 和各版逐帧输出保留在原工作区的 build 目录。这里只随代码提供结果、逐手记录、摘要与测试。以下命令从项目根目录运行，使用启用断言的 Python。原始选样、封存与评分各自独立，禁止将人工确认或事后估计作为当时策略输入。

### GitHub 版本与本机冻结环境

本轮使用的本机摄影台当时还包含另一项规则版本开发。GitHub 提交仅带上 B11 视觉采样所需的兼容接口，`brain/virtual/plan.py` 和 `brain/virtual/generate.py` 的源码摘要与[原冻结记录](freeze.json)不同。发布前已在独立目录重新编译裁判和 B10，用原种子和专项场景复建全部 20 份牌局计划，逐份 SHA-256 均与选样清单一致。V19 单独转头的样例计划也逐字节吻合。原片没有重新渲染。

原冻结清单保持原样。仅有 GitHub 源码时可运行下方归档检查。对旧缓存运行严格的 `resume_blind.py verify` 还需要原冻结环境，换环境后源码不一致会被拒绝。

## 不需要渲染的检查

```sh
.venv/bin/python -B -m unittest brain.tests.test_resume_evidence brain.tests.test_resume_hand brain.tests.test_joint_vision brain.tests.test_v20
node --test brain/tests/{practice,replay,turn_order,continuity,resume}_test.cjs
```

## 旧盘开发回放

需要 V16 起的历史录像、封存观测、标注、Node 以及 `build/v18/core/mingju_review`。按原始视频摘要校验旧观测后重放，先生成候选，再按真实时点和局面核对。原成绩以 V18.3 第 3 版的逐手改动为准。

```sh
V=brain/vision/tiles
E=brain/evidence/vision-joint
.venv/bin/python -B "$V/resume_score.py" build/v184/audit --ablate --workers 3
.venv/bin/python -B "$V/resume_hand_check.py" build/v184/audit --summary "$E/dev-hand.json"
.venv/bin/python -B "$V/resume_diagnose.py" build/v184/audit "$E/dev-draws.json"
.venv/bin/python -B "$V/v20_history.py" build/v20-neon/fusion --workers 2
.venv/bin/python -B "$V/resume_evidence.py" build/v184/audit --v20 build/v20-neon/fusion
.venv/bin/python -B brain/tests/resume_manual.py
```

## 本轮独立新盘

[预登记](../../../.scratch/vision-resume/validation.md)先固定目标和选样条件。[选样](selection.json)记录了旧 285 副牌墙之外新选的 20 副牌墙及计划和设置摘要。两批常规各 8 盘，另有 4 盘按动作选取的专项。原摄影台 B11、长沙 cs-v1、四川 sc-v1，1024×576，每秒 5 帧。原有的 B10 只收到规则、定缺、本人手牌和按座位分组的公开牌。看清一张牌、完整局面正确、可比较本人出牌是三个不同指标。

1. 在空目录第一次使用 `resume_rounds.py select`，把选样记录另存到实验目录。核对历史去重与各批座位后执行 `resume_rounds.py render`。可并行处理不同批次，按各批原有锁保护写入。
2. 在识别前运行 `resume_blind.py freeze` 固定 [程序、权重、计划与 B10 摘要](freeze.json)。识别子进程在临时目录中接收匿名 clip.mp4 和运行文件，不复制标注和牌墙。原视觉和 V19 各自完整解码，自动牌谱同时保存长沙与四川万、筒、条各分支。V20 的前向、离线和分帧复核分别保存。每盘两套观测、两套牌谱文件、两套跟踪结果共 6 个文件。
3. `resume_blind.py predict --watch` 只封存已渲染完的录像。收到全部 20 份收据后才建立总清单。评分时重新校验选样、代码摘要、所有录像、输出和标注，再分别核对候选与原检查点。开分后不得据此更换样本或声称同墙重测为新盲测。

本机已有选样，不重复创建。以下仅对本轮既有清单核对和复算，不改动原片与预测结果。

```sh
V=brain/vision/tiles
D=build/v184/new
E=brain/evidence/vision-joint
.venv/bin/python -B "$V/resume_rounds.py" validate "$D"
.venv/bin/python -B "$V/resume_blind.py" verify "$D"
.venv/bin/python -B "$V/resume_blind.py" score "$D"
.venv/bin/python -B "$V/resume_evidence.py" "$D/results"
.venv/bin/python -B "$V/resume_diagnose.py" "$D/results" "$E/blind-draws.json" --blind
.venv/bin/python -B "$V/resume_cases.py" "$D/results"
```

重新编译或更换电脑后可执行不依赖原片的检查。若 B10 二进制摘要不符，保留原冻结清单，用新的实验目录记录复现条件。

## 桌面交互检查

```sh
export CHROMIUM='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
export NODE_PATH="$PWD/build/external-web/node_modules"
U=$(./试用V18.4录像复盘.command --server-only)
A=$(./试用V19录像复盘.command --server-only)
B=$(./试用V20录像复盘.command --server-only)
node brain/tests/resume_ui.cjs "$U" build/v183/revision build/v184
node brain/tests/joint_ui.cjs "$A" "$B" build/v19/shots/3bfeae7440044e65/video.mp4 build/v184
```

V18.4 浏览器测试使用原片和封存观测，核对来源、证据时间、短片回放、更正、撤销、重做、规则切换、窄屏与清空。V19、V20 浏览器测试用真实 HTTP 取帧与识别请求，核对时间戳、候选显示、事后复核和牌谱不变性。

## 开分后的补充核查

使用与上节相同的环境变量、V19 地址、本轮源码与完整盲测缓存。第一组生成可查阅的逐手表及专项说明，第二组重放一个已知开局断点，核对人工恢复、撤销和重做。人工测试不改写封存文件或自动成绩。

```sh
.venv/bin/python -B "$V/joint_results.py"
cp "$D/results/cases.json" "$E/cases.json"
node brain/tests/joint_manual_ui.cjs "$A" "$D" build/v184/manual-blind.json
.venv/bin/python -B brain/tests/joint_manual.py "$D" build/v184/manual-blind.json
```
