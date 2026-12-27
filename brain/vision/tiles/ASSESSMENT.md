# V06 整盘记牌评测

[本机回看](../../../outputs/vision-evaluation/rounds/index.html) · [结果与限制](../../evidence/vision-evaluation/README.md) · [评测约定](../../../.scratch/vision-evaluation/spec.md) · [V05 输入格式](TRACKING.md)

## 看一盘，查一次错

[打开记牌评测.command](../../../打开记牌评测.command) 默认进入 [V15C 常规对照](V15.md)，用 `./打开记牌评测.command --stress` 看最后一轮专项组，用 `./打开记牌评测.command --v15b` 看第二轮，用 `./打开记牌评测.command --v15` 查看首轮，用 `./打开记牌评测.command --v14` 查看 V14，用 `./打开记牌评测.command --v13` 查看 V13，用 `./打开记牌评测.command --v12` 查看 V12，用 `./打开记牌评测.command --v11` 查看 V11，用 `./打开记牌评测.command --v10` 查看 V10，用 `./打开记牌评测.command --v09` 查看 V09，用 `./打开记牌评测.command --v08` 可查看 V08。回看本轮 V06 原始两盘请运行 `./打开记牌评测.command --v06`。也可解压[离线回看包](../../../outputs/vision-evaluation/rounds.zip)，保留编号子目录，用浏览器打开其中的 index.html。页面自带数据，不需要联网、登录或本机服务。

1. 在上方选录像。先看「弃牌」，筛选「漏记」或「多报」。点一项定位到可读画面或报出时刻。下方分别写明标准答案和程序观测。能看清、能认出和报出动作是三项不同的检查。
2. 青色实线表示标注，橙色虚线表示识别框。两者时刻不同时，点「看报出帧」切换，点「回到此项」返回。上下键选择条目，左右键逐帧查看，帧号从 0 开始。
3. 进入「局面」筛选「副露核对」。对照吃碰后的原牌河与副露，注意来源是否有证据。进入「追踪」查看跨区换号和短时失联。「牌面」列出漏框、错认、未报牌名、位置错误以及没有匹配标注的框。
4. 展开底部汇总，查看两盘合计及判断方法。条目数量包括正确弃牌和待核案例，一张牌也可能在多帧出现。不要把条目总数当作错误数。

### 换一段自己的摄影台录像

在项目根目录执行以下命令，传入摄影台生成的目录或其中的 video.mp4。脚本会另建一个开发回归目录，不会覆盖两盘记录。必须保留同步答案。实拍录像只有画面时可用[连续追踪](TRACKING.md)，无法自动得出准确率。

```sh
./打开记牌评测.command --v06 outputs/virtual-table/runs/0f5ba52814084baa
```

## 重建整盘测试

实测 Python 3.12、OpenCV、NumPy、SciPy 和 ffprobe。重新生成录像还需要[摄影台环境](../../virtual/STUDIO.md)、Blender、FFmpeg 和本地裁判。以下为仓库根目录的 zsh 命令，选择尚未使用的工作目录。两盘共 1,029 帧，离线渲染需要较长时间。重跑第一条 Python 命令可复用相同配置的完片或已校验的分段。

```sh
V=brain/vision/tiles
D=build/reproduce-v06
mkdir -p "$D"
.venv/bin/python -B "$V/make_rounds.py" "$D/rounds"
jobs=("$D"/rounds/????????????????)
.venv/bin/python -B "$V/assessment.py" "${jobs[@]}" --infer --full --predictions "$D/pred" --out "$D/review"
.venv/bin/python -B "$V/check_assessment.py" "$D/rounds" "$D/pred" "$D/review" "$D/review.zip" "$D/checks.json"
.venv/bin/python -B "$V/trace_assessment.py" "$D/rounds" "$D/pred" "$D/review" "$D/traces.json"
open "$D/review/index.html"
```

录像目录名由摄影台随机生成，显示顺序随参数顺序变化。按 seed 和整墙摘要识别同一局。若已有本机保存的输入，可直接复算下方两盘，跳过渲染和推理。使用[复算包](../../../outputs/vision-evaluation/reproduce.zip)时，将 `D` 改成解压出的 reproduce 目录。复算包含完整裁判标注，限离线核对。

```sh
V=brain/vision/tiles
D=build/v06
.venv/bin/python -B "$V/assessment.py" "$D/rounds/6b40a669ad5f4db0" "$D/rounds/0e296fc998064dcb" --predictions "$D/pred" --full --out "$D/recheck"
```

- `--infer` 对每个 MP4 执行 [blind.py](blind.py)。子进程所在的临时目录只含统一名 clip.mp4、观察代码和四个权重。推理把结果写为 tracks.jsonl，保存输入、观察代码、权重和输出摘要。可单独运行 `.venv/bin/python -B brain/vision/tiles/blind.py 视频路径 新预测目录`。此处按数据流隔离，不提供恶意程序沙箱。
- 评分先复核摘要，再用 [ledger.py](ledger.py) 按时间顺序处理观测。预测不接收裁判、事件、绝对座位、实体编号或真值坐标。随后才载入标注，核对时长、解码帧、时间戳、牌墙、动作窗口、逐张轨迹和分组。使用带断言的 Python。
- `--full` 拒收截取片段。默认只收测试分组并排除已列入 V01–V05 清单的牌墙。任意分组或往期样本加 `--development`，页面标为开发回归。两种模式均拒绝同墙重复和整盘、片段混算。输出目录须全新。评分中途失败不会发布半份报告。
- [check_assessment.py](check_assessment.py) 用 V05 原评分器交叉核对相邻帧、跨区转移与可见弃牌分母，并检查各项加总、文件摘要及压缩包完整性。[trace_assessment.py](trace_assessment.py) 仅在事后按画框追查误报的真实区域、漏记窗口中的逐帧观测与他家摊牌时间，不改变分数。

## 旧版蓝背录像

旧版摄影台将小号蓝背牌具的背面采样点放在了背板里面。整盘出现完全入画的牌背但可见数始终为零时，校验会失败。旧片段也可能有同样的问题。用下列命令将旧蓝背录像复制到新目录并重投影牌背。保留旧目录，评分时使用新副本，目录末级名称与原预测保持一致。新生成的录像直接使用修正后的几何位置。

```sh
job=build/v45/confirm/3d5a2c87900448d6
blender -b --factory-startup --python-exit-code 1 -P brain/virtual/relabel_backs.py -- "$job" "build/checked/${job##*/}"
```

脚本检查所有帧的相机、时间和所有牌的身份、座位、运动及正面标注。任何不一致都会停止。重新渲染 V01 训练数据或 V05 样本时，蓝背标注也会变化，切勿把新标注下的成绩与历史旧口径直接比较。

## 判定方法

| 项目 | 怎样计数 |
|---|---|
| 几何清晰正面 | 80 个采样点全部入镜，至少 64 点可见，四边形面积至少 320 平方像素。排除他家手牌。匹配仅按四边形交并比至少 0.5，一一配对后再检查牌名。清晰总数等于命中、错牌、拒答、漏框之和。真实可读性还会受模糊、反光影响 |
| 位置与身份 | 按本人、右家、对家、左家编号 0–3。可见至少 24 点时核对编号。相邻统计要求两帧都匹配。跨区要求相邻的两个已匹配稳定区域各可见至少 48 点，含发牌。短失联从上次匹配到首次可见不超过 3.5 秒，重现首帧漏检也记失败。完全出画优先归为出画，其余按实际遮挡标记 |
| 可见弃牌 | 从落地至取走前，最多 1.5 秒。正面可见至少 64 点且面积达标的帧至少两帧。只有部分证据归入待核，完全没看到正面归入未见。片段右边界截断且无法判断的另列 clipped。未见和待核均不进入可见分母，碰巧报对也不计命中 |
| 事件错误 | 估计时刻与落地时间相差最多 1.5 秒，优先一一配对座位和牌种都正确的事件，再核对单项错误和其他错误。同一连续段同一编号只能计一次。重复、多报、未知分别计数。按报出顺序检查是否倒序，倒序可与其他错误重合 |
| 局面 | 同一跟踪编号、座位、区域和牌种连续两帧相同才记入。失去画面后最多保留 3.5 秒，记录陈旧条目，移动、翻背、转区或重置可提前移除。新出现一列牌不推断先后。只回放 V05 实际报出的弃牌。未知完整性始终保留，不能自动给出教学建议 |
| 检查点 | 从理牌起，取各动作结束后最多 0.6 秒且早于下一动作的最后一帧。按区域、座位、牌种和张数核对，含画外牌。各区域全对率仅计该区域真值非空的检查点。总局面要求本人手牌、四家牌河和四家副露同时全对。另列所有 13 或 14 张本人手牌都清晰时的当前帧识别，不与短时记忆混用 |
| 吃碰杠 | 按已公开实体核对接收方相关牌种的累计张数及原牌河同种牌是否多记。只有同一真实实体在两个区域都匹配、牌名座位正确且追踪编号接续，才报告编号证据。动作名来自评分答案。没有证据不补写来源，不自动裁决和牌、换三张或定缺 |

每盘保留 report.json、cases.jsonl、ledger.jsonl、receipt.json、checksums.json 和用于回看的 MP4。summary.json 跨盘加总分子和分母。报告内 private_named 表示真值属于其他座位手牌、检测输出却带牌名。和牌亮牌及结束摊牌也在这个范围，需结合事后核查区分。back_named 单独检查牌背。原始渲染没有逐牌反光掩码，按场景光照记录。受控模糊只按摄影台模拟半径分组。

## 测试

```sh
.venv/bin/python -B -m unittest brain.tests.test_tiles brain.tests.test_tracking brain.tests.test_assessment
.venv/bin/python -B brain/virtual/test_generate.py
.venv/bin/python -B brain/vision/tiles/check_conditions.py build/v06/checked-clips/???????????????? --out build/reproduce-v06/conditions
node brain/tests/assessment_ui.cjs outputs/vision-evaluation/rounds/index.html
for job in build/v06/rounds/????????????????; do
  blender -b --factory-startup --python-exit-code 1 -P brain/tests/back_projection.py -- "$job"
done
```

模糊对照使用 [V05 追加的四段录像](TRACKING.md)和相同编码设置。本机 checked-clips 中两段蓝背录像已重投影，其余原样复制。新环境可直接用修正后的摄影台生成四段作为输入。浏览器测试需要 Playwright 和能播放 H.264 的 Chromium，可用 CHROMIUM 指定可执行文件。页面只访问本地文件。
