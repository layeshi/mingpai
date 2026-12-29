# V21 复核方法

在仓库根目录运行。需要本机 Python 环境、Node、现有模型与 B10 二进制。试用入口单独构建 `build/v21/core/mingju_review`。基准核验会检查上轮冻结的 `build/v18/core/mingju_review` 和相关文件，请保留原文件。合成摄影台需要原版人物素材、Blender、FFmpeg 和 B11 对局程序。归档中不包含视频及原始观测。

## GitHub 版本与冻结环境

发布前用待提交的源码单独编译了 B11 裁判和 B10 比较程序。按[已选的 20 盘](holdout/selection.json)重建动作计划和画质设置，逐份摘要均吻合。B10 二进制摘要也相同。验证复用原片，没有重新渲染。

当时的本机工作区还包含并行开发的竞技场和摄影台改动。此提交只保留视觉基准所需的规则版本接口。共享文件 `brain/arena/live_table.py`、`brain/virtual/plan.py`、`brain/virtual/generate.py` 和裁判构建路径与[原冻结记录](holdout/freeze.json)有差异。严格复核旧缓存需要原始冻结环境。原收据及摘要保留不变。只有仓库源码时，可按下方「回归检查」验证归档和分母，依赖本机原片的测试会跳过。

历史筛查使用 [V19 加 V18.4 的 16 盘常规录像](../vision-joint/README.md)。[机位统计](baseline/机位与原片.csv)对应 9,016 帧，[超量记录](baseline/超量帧.csv)逐帧记录 156 次冲突。[左家实体匹配](baseline/左家逐帧匹配.csv)、[19 个错误候选的来源线索](baseline/本轮-joint-来源线索.csv)和[两次漏报](baseline/两次漏报.csv)仅用于开分后排查。排除牌墙依照[预登记](../../../.scratch/vision-public-actions/validation.md)及 [reserve 函数](../../vision/tiles/public_rounds.py)计算。

## 旧片对照

[归档清单](files.json)覆盖本轮开发数据。[并行分工](parallel.json)记录 agy 的模型、任务状态以及初审、交付、集成三个时点的文件摘要。三项独立后端工作分别为重复占位、空间成组与动态采样。Codex 负责复审、整合、牌谱、复盘界面、受控人工评测、策略核对和盲测。交付稿经复核修改，归档成绩以集成版实测为准。

以下脚本复算已开分组。把 V18.4 联合封存目录保留在 `build/v184/new`，历史组需本机 130 盘原观测。每个开关组都计算原牌谱和新牌谱。开发集不能用于声称独立验收通过。

```sh
set -e
py=.venv/bin/python
v=brain/vision/tiles
d=build/v21
mkdir -p "$d"
"$py" -B "$v/public_audit.py" "$d/control"
"$py" -B "$v/public_audit.py" "$d/occupancy" --enable occupancy
"$py" -B "$v/public_audit.py" "$d/meld" --enable meld
"$py" -B "$v/public_audit.py" "$d/combined" --enable occupancy meld
"$py" -B "$v/public_audit.py" "$d/combined-history" --history --enable occupancy meld
"$py" -B "$v/assisted_coverage.py" "$d/combined" "$d/manual-recent"
"$py" -B "$v/assisted_coverage.py" "$d/combined-history" "$d/manual-history"
"$py" -B "$v/public_rounds.py" check --audits "$d/combined" "$d/combined-history" "$d/control"
```

高帧率试验需要原有 `build/v19/{mid,shots,controls}` 的 15 条短片，处理时间随负载变化。策略兼容试验只链接本机已有的三个静态库，使用合法玩家视角。没有改动原 B10 请求格式。

```sh
"$py" -B "$v/adaptive_eval.py" build/v19 -o "$d/adaptive-final.json"
cmake -S brain -B "$d/policy" -DCMAKE_BUILD_TYPE=Release
cmake --build "$d/policy" --target mingju_cs_v2 --parallel 3
c++ -std=c++17 -O2 -Ibrain/include brain/tests/lesson_policy_test.cpp \
  "$d/policy/libmingju_cs_v2.a" "$d/policy/libmingju_b15.a" "$d/policy/libmingju_core.a" \
  -o "$d/policy/lesson_policy_test"
"$py" -B "$v/lesson_policy.py" "$d/policy/lesson_policy_test" >"$d/policy.json"
```

下列命令会更新本目录的开发归档。先生成逐盘基础档案，再计算逐手交叉核对和计时，最后更新全套摘要。

```sh
"$py" -B "$v/public_evidence.py" "$d" --chosen combined
"$py" -B "$v/public_detail.py"
"$py" -B "$v/public_evidence.py" "$d" --chosen combined
```

## 独立验证

本轮预登记在 [validation.md](../../../.scratch/vision-public-actions/validation.md)。选样命令仅用于本轮首次准备，不能在同一目录重新选样或冻结。再次接触这些牌墙时按已知组处理。后续新盲测应另设起点并加入本轮全部排除项。

```sh
root="$d/new"
"$py" -B "$v/public_rounds.py" prepare --root "$root" --audits "$d/combined" "$d/combined-history" "$d/control"
"$py" -B "$v/public_blind.py" freeze "$root" --audits "$d/combined" "$d/combined-history" "$d/control"
```

渲染使用各组自己的锁，已完成的原片不会重复渲染。可在另一终端提前启动 `predict --watch` 等待新视频。识别仅获得影像、冻结的代码和模型。评分器在全部封存后才读取原动作与标注。下列串行运行顺序与流水处理共用同一组收据。

```sh
"$py" -B "$v/public_rounds.py" render --root "$root"
"$py" -B "$v/public_blind.py" predict "$root" --watch
"$py" -B "$v/public_blind.py" verify "$root"
"$py" -B "$v/public_report.py" "$root"
```

`public_report.py` 校验收据、计分并输出 `holdout/`。直接对照 `control` 为原 V19 加 V18.4，次对照 `secondary` 为旧视觉加 V18.3，`candidate` 为 V21。常规分两批，专项单独统计。自动评估不读取人工脚本，不调用动态抽帧，继续使用 B10。逐盘诊断在评分完成后从封存文件导出，包含同片前后成组时点、来源疑点和按标注核对的位置增减。

### 双机渲染与中断恢复

本轮两批常规各自的第 6、7 号槽分给 Mac mini，其他任务留在 MacBook。分配发生在计划冻结之后、对应原片开工之前。每个节点按整盘分工，同一盘只使用一份原片。Mac mini 收到冻结的 `plan.json` 和 `settings.json`，单路渲染并返回带收据的视频和标注。两台设备均使用 Blender 5.2.0 LTS、Cycles Metal 与 FFmpeg 9.1。不同设备渲染的像素可能有细微差异，四盘均为机位 3，不能用这一组数据区分硬件和机位差异。

回收使用独立暂存路径。以下命令只适用于仍在原队列等待的整盘，禁止对已启动或已封存的任务重复导入。需要传入冻结清单中的 `clip` 以及已取回的 `archive` 文件路径。

```sh
"$py" -B "$v/public_import.py" "$root" "$clip" "$d/mini" --archive "$archive" --stage-only
"$py" -B "$v/public_import.py" "$root" "$clip" "$d/mini"
```

先检查文件清单、两个输出摘要、逐帧时间、画幅和 108 张牌的实体标注。再取得组内渲染锁，复查冻结摘要和本机状态，装入原片与标注，最后原子更新完成状态。本机队列应跳过已分给节点的任务。回收收据与预测收据分别保管。归档时按原片和标注摘要再次匹配，见 `holdout/render-receipts.json`。所有识别和计分都在 MacBook 运行。

MacBook 重启后，先核验冻结清单与已有收据，再从已有完整渲染分段继续。未封存的临时识别输出隔离保存，按原片从头识别。已完成的封存记录保持原样。重新验证收据需要当时的模型、B10 程序与冻结环境。紧凑归档可独立核对分组、分母及逐手合计。

## 回归检查

```sh
.venv/bin/python -B -m unittest brain.tests.{test_joint_vision,test_resume_hand,test_resume_evidence,test_v20,test_replay_advice,test_lesson_policy,test_public_evidence,test_public_audit,test_public_import,test_assisted_coverage,test_occupancy_review,test_adaptive_sample,test_meld_evidence}
node --test brain/tests/{practice,replay,turn_order,continuity,resume,public_actions,review_priority}_test.cjs
```

浏览器回归可运行 `./试用V21录像复盘.command --server-only` 取得本机网址。将网址作为第一个参数传给 `node brain/tests/review_priority_ui.cjs`，后两个参数为 `build/v184/new` 和截图输出目录。需有 Playwright 及 Chrome。脚本用本机真实播放器、已有逐帧观测和 B10 比较请求，验证跳过、回看、确认、撤销、切换规则与录像。它不衡量实际用户的操作能力。
