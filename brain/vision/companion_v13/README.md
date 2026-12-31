# Companion v1.3 评测工具

[长局选样与边界](../../evidence/vision-companion-v1.3/prereg.md) · [开发任务](../../../.scratch/vision-companion-v13/spec.md)

## 复现范围

本次提交包含程序、测试、评测报告和文件摘要。模型、原始录像、推理快照及回放缓存保存在本机，单独克隆仓库无法直接播放。2026 年 12 月 31 日评测时，工作区的 `brain/arena/live_table.py`、`brain/virtual/` 和 `brain/vision/tiles/` 下共 11 个共享文件与提交基线 `15cb167` 不同。复核历史结果时请使用原始快照，按[候选文件清单](../../evidence/vision-companion-v1.3/candidate-freeze.json)核对。保留摘要检查，避免将不同运行环境的结果混入原批次。

## 当前队列

从项目根目录运行 `.venv/bin/python -B -m brain.vision.companion_v13.status`。状态区分已渲染帧、校验过的整盘、已封存的预测和完整报告。任务根目录为 `build/companion/v13`，模型与原片均在本机。Mac 上的渲染任务由 caffeinate 在运行期间避免闲置休眠。重启或退出登录后需核实进程，不凭旧的 running 文件判断。

初次登记、渲染、基线预测的入口分别为以下三行。已有队列时先检查运行状态，渲染按已校验的分段继续。生成器低于 16 GiB 空间会标记暂停。已有原片和收据不会重新选样。

```sh
.venv/bin/python -B -m brain.vision.companion_v13.studio
.venv/bin/python -B -m brain.vision.companion_v13.render
.venv/bin/python -B -m brain.vision.companion_v13.trial baseline --wait
```

基线与开发候选只处理开发和专项。输出位于 `runs/<阶段>` 下，`freeze.json` 记录代码、模型及配置，`prediction-*.json.gz` 保存推理和展示，`seal-*.json` 逐盘封存。独立组在候选定型后单独运行。评分前统一检查 `sealed.json`，总结见 `report.json`。旧版基线冻结时没有单独的 backend 字段，沿用 OpenCV。

## 本机实验

```sh
uv pip install --python .venv/bin/python --target build/companion/v13/bench-env --no-deps --only-binary :all: onnxruntime==1.32.0
PYTHONPATH=build/companion/v13/bench-env VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B -m brain.vision.companion_v13.benchmark --backend coreml
.venv/bin/python -B -m unittest discover -s brain/tests -p 'test_companion*.py'
```

`benchmark` 只允许四盘已公开的开发录像。可选 `--clip cover` 单独测试。默认陪打入口没有变更。实验参数为 `opencv`（原始计算）、`ort`（仅 Finder 走 CPU）、`coreml`（Finder 与 Faces 走 Core ML，未支持的节点由 CPU 处理）。是否使用苹果神经网络引擎需另行测量。首次加载耗时不包含在每帧统计内。

硬件对照可运行 `.venv/bin/python -B -m brain.vision.companion_v13.trial coreml-control --backend coreml --wait`，每盘等对应的基线评分完成后再执行。当前登录会话已启动渲染、原方案与 Core ML 对照三项任务，见 status 输出。对照方案的 5 盘与基线一致，未自动选为盲测候选。

## 独立浏览器入口和动作诊断

以下命令在项目根目录执行。v1.3 开发服务使用独立的本机端口，保留默认入口配置。启动时检查新录像的收据，未完成的长局不会显示在实时列表中。

```sh
export PYTHONPATH=build/companion/v13/bench-env VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m brain.vision.companion_v13.viewer --port 8836
```

自动测试创建临时服务，顺序播放指定录像，退出后回收临时服务。已完成的记录会再次核对，使用新目录可重新测量。

```sh
.venv/bin/python -B -m brain.vision.companion_v13.browser_sweep build/companion/v13/browser-long --wait-control
.venv/bin/python -B -m brain.vision.companion_v13.diagnostics coreml-control natural
```

当前登录会话的 `local.mingju.companion.v13.browser` 任务会等每盘 Core ML 对照出分后再做浏览器测试。速度复测请与其他推理错开。动作诊断读取已封存的预测与完整标注，仅在整组报告生成后允许分析独立组。将上例的 `natural` 换为 `repeat`、`claimed`、`concealed`、`upgrade` 可分析四盘专项。可见性统计沿用摄影台阈值，正面可见至少 64/80 个采样点且投影面积至少 320 像素。加杠单列第四张，手牌恢复要求出牌后连续两帧正确，且在下次本人的手牌变化之前。

## Mac mini 协同渲染

本次在 Mac mini 的独立目录 `AI-glass-render/companion-v13` 使用已有摄影台运行文件。节点登记 5 个可派发片号。Mac 主机的 `mini.py` 按顺序只提交整盘 `plan.json` 和 `settings.json`。派发前检查本机未开工、文件摘要与预登记一致、前方尚有足够未完成帧数。余量不足的任务由原队列继续处理。主机收到完整视频和标注后，在独立临时目录验收，再在本机渲染锁下安装。仅本机可以签发最终渲染收据、运行识别和评分。

主机状态命令显示接收进程和最近一次远端轮询时间。远端在制帧数不计入本机已安装帧数。只有已封存成片计入 verified_games。远端心跳过期时先检查 SSH 控制连接和 mini 上的活动进程。禁止凭旧状态覆盖已开工的盘。SSH 保持主机验证，显式禁用跳板和代理。机器地址及凭据不写入代码。

## 固定批量候选

`coreml-static` 使用固定批量分类网络，`coreml-grip` 另外监测已清晰识别的目标牌是否被遮挡。当前开发对照任务运行 `.venv/bin/python -B -m brain.vision.companion_v13.trial grip-test --backend coreml-grip --wait`，串行等待每盘的原浏览器对照结束，封存新预测后再测该盘页面。测试服务及其子进程应沿用上面的隔离依赖目录。默认入口不受影响。该任务只覆盖开发和专项，未启动盲测。

```sh
PYTHONPATH=build/companion/v13/bench-env VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B -m brain.vision.companion_v13.viewer --backend coreml-grip
```

## 定型与独立评测

开发与专项验证完成后才运行 `trial candidate`。确定采用的后端后，`trial blind` 必须沿用同一个 `--backend`。程序会核对候选的五盘报告、每份预测、代码、模型、运行库和评分程序，盲测快照同时记录对应的候选摘要。如果任一输入已变化，禁止以新版本替换定型结果。十盘封存前只读渲染收据与匿名录像。评分入口即使只请求单盘，也会先校验全部十盘预测和收据。

## 遮挡和累计错误

`coreml-recovery` 在固定批量和遮挡撤销基础上增加转头后的历史核对，仅供开发验证。当前登录任务等待同片的 `browser-grip` 记录完成再启动，首盘额外让出本机资源给正在运行的第二盘对照。正式选择版本前先检查每手错误、响应和处理延迟。

```sh
.venv/bin/python -B -m brain.vision.companion_v13.trial recovery-test --backend coreml-recovery --wait
.venv/bin/python -B -m brain.vision.companion_v13.results baseline --clip repeat --save
```

`results` 汇总每一帧处理时间，保留首次提示、完整响应集合、错报动作、向听变化及未看全的手牌。统计中的 `restored` 要求落桌后连续两帧记忆正确。`full_reread` 是实际识别到全部正确手牌的首帧。两者都限定在下一次本人手牌变化之前。独立组只支持整组报告，禁止筛选单盘重算。汇总文件位于 `build/companion/v13/summaries/`。

## 当前实验后端

`coreml-fixed` 还把 1024×576 整幅检测固定到原始输入大小。副露局部图保留动态尺寸。`coreml-kongs` 增加本人可补张提示、手内四张成组、加杠和杠后响应核对。对方弃牌时的吃、碰、杠、胡与本人摸牌后的补张选项分开评分。补张提示不代表应该执行该动作，也不代表能执行锁手开杠。

```sh
PYTHONPATH=build/companion/v13/bench-env VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B -m brain.vision.companion_v13.viewer --backend coreml-kongs --port 8836
.venv/bin/python -B -m brain.vision.companion_v13.trial finder-test --backend coreml-fixed --wait
.venv/bin/python -B -m brain.vision.companion_v13.trial kong-check --backend coreml-kongs --wait
```

先运行已登记的开发对照，再串行运行后两个试验。每个试验首次启动时冻结快照，后续修订不能混入原试验。本人可补张以原裁判每次摸牌的合法动作核对，报告中的 `own_supplements` 单列命中、错误与窗口外提醒。画面不能判定是否开杠锁手时，保守暂停吃碰杠建议。B10 在本人有四张成组后继续暂停。

## 使用冻结版本

在本机双击根目录的「打开 AI 陪打 v1.3.command」。主机需有当前候选快照、5 盘已验收的开发与专项成片、V24 本地权重、项目 Python 环境和隔离的 ONNX Runtime。启动器在本机 8836 至 8845 端口间选择空闲端口，再次启动复用同版本服务。原「打开 AI 陪打.command」保持不变。

启动后默认显示本人四条可补张的画面，选择「接牌成杠」可查看七万可吃、碰、杠提示。点「从头播放」看完整对局，点「实时识别」从第一帧重新计算。选择「连续碰牌与转头」可看补看提示和后续补记。已补记的历史动作不在镜片上重新播报。回放压缩包由 `showcase` 使用候选真实识别记录和原片逐帧生成，独立组不加入界面。

```sh
"./打开 AI 陪打 v1.3.command" --server-only
.venv/bin/python -B -m brain.vision.companion_v13.results candidate --save
.venv/bin/python -B -m brain.vision.companion_v13.results blind --save
```

如需从同一登记重新运行，先在独立工作目录完成开发与专项，再用 `trial candidate --backend coreml-kongs` 验证并冻结版本。本次独立评测等待十盘正式成片收据齐全后执行 `trial blind --backend coreml-kongs --wait`，校验同一版本的程序及模型，全部预测封存后统一评分。保存的报告不可覆盖。命令中的 `trial` 指 `.venv/bin/python -B -m brain.vision.companion_v13.trial`。当前任务目录已有控制进程时，不需手动重复启动。

Mac mini 在首批任务之后另排了一盘，使用 `mini-extra` 的独立名单和回传目录。远端两批共享一个渲染锁，串行执行。两份名单没有重叠，所有视频均在同一选样清单内。未修改最初的 15 盘抽样规则或分组。

## 复核已评分结果

```sh
.venv/bin/python -B -m brain.vision.companion_v13.results blind --save
.venv/bin/python -B -m brain.vision.companion_v13.postmortem
NODE_PATH="$PWD/build/external-web/node_modules" LIVE_TEST=showcase node brain/tests/companion_viewer_ui.cjs http://127.0.0.1:8836/
```

复核脚本从已封存的十盘报告读取逐手结果，不执行新预测。报告文件位于 [v1.3 证据目录](../../evidence/vision-companion-v1.3/README.md)。浏览器检查使用启动器实际返回的地址。播放器帧号比报告中的数组下标大 1。
