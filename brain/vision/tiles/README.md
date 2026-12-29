# 明局 · 自由牌桌识别

[单帧测试](../../evidence/vision-tiles/README.md) · [区域与追踪测试](../../evidence/tracking/README.md) · [本机识别页](http://127.0.0.1:8779/) · [虚拟牌局摄影台](../../virtual/STUDIO.md)

[整盘记牌评测与错误回看](ASSESSMENT.md) · [两盘实测记录](../../evidence/vision-evaluation/README.md)

[V07 双模型识别与同盘对照](V07.md) · [新牌墙评测](../../evidence/vision-retrain/README.md)

[V08 动作与记忆局面](V08.md) · [新旧同盘测试](../../evidence/vision-actions/README.md)

[V18.4 来源与间隔复核](V18.4.md) · [V19 取景和读牌](V19.md) · [V20 多候选与事后回看](V20.md) · [三版联合验证](../../evidence/vision-joint/README.md)

[V18.3 连续复盘](V18.3.md) · [V18.3 同盘对照](../../evidence/vision-continuity/README.md)

[V18.2 在场座位与迟到副露](V18.2.md) · [V18.2 同盘对照](../../evidence/vision-turn-order/README.md) · [V18.1 复盘](V18.md) · [V18.1 验收](../../evidence/vision-replay/README.md)

[V17 记牌复核与练习牌谱](V17.md) · [同盘验证](../../evidence/vision-verify/README.md)

[V16 副露与手牌恢复](V16.md) · [三版验证](../../evidence/vision-recovery/README.md)

[V15 跨区记牌复核](V15.md) · [V14 与 V15 常规及专项测试](../../evidence/vision-reconcile/README.md)

[V14 弃牌落位与牌河保留](V14.md) · [V13 与 V14 八盘同盘测试](../../evidence/vision-rivers/README.md)

[V13 牌河与跨区移牌](V13.md) · [V12 与 V13 八盘同盘测试](../../evidence/vision-moves/README.md)

[V12 副露分组与持续记忆](V12.md) · [V11 与 V12 八盘同盘测试](../../evidence/vision-packs/README.md)

[V11 弃牌复核与副露补记](V11.md) · [V10 与 V11 同盘测试](../../evidence/vision-settling/README.md)

[V10 快速报牌与跨区换号](V10.md) · [V09 与 V10 同盘测试](../../evidence/vision-identity/README.md)

[V09 吃碰转移与换三张](V09.md) · [V08 与 V09 同盘测试](../../evidence/vision-claims/README.md)

## 首次使用

想看本人出牌、比较合法打法，双击[试用 V18.3 录像复盘](../../../试用V18.3录像复盘.command)。按[试用说明](V18.3.md)导入整盘录像，暂停后选择规则、回看出牌前画面，核对后再比较。只看已评分的逐手案例可运行 `./打开记牌评测.command --v183`。[V18.2 对照入口](../../../试用V18.2录像复盘.command)、[V18.1 对照入口](../../../试用V18录像复盘.command)及原有 `--v18` 评测保留。

需要更正座位、把公开弃牌同吃碰杠对照或导出练习牌谱时，双击[试用 V17 牌面识别](../../../试用V17牌面识别.command)。选择录像后点击「连续识别」，打开「练习牌谱」。从[第一段示例与操作步骤](V17.md)开始。牌谱与更正只保存在当前连续段，切换或拖动进度前请导出。

[牌桌分区与视频追踪操作说明](TRACKING.md) · [录像与逐帧结果](../../../outputs/tracking/tracking-samples.zip)

在 Mac 上双击项目根目录的 [打开牌面识别.command](../../../打开牌面识别.command)。默认仍使用 V14。另有 [试用V15牌面识别.command](../../../试用V15牌面识别.command)，可独立体验 V15C。先看自动载入的绿背样例或选择「蓝背样例」，点牌名或框检查原始局部。默认隐藏牌背框，勾选「牌背」可检查漏检。选择一段摄影台录像，拖动时间条查看单帧或点击「连续识别」，暂停后可导出本帧 JSON。连续预览默认每次前进 0.1 秒，5 帧/秒的录像可选 0.2 秒。记忆局面按座位列出吃、碰、杠和未成组的牌。浅黄色代表先前的读数，虚线框标出超过 30 秒仍有依据的弃牌，点牌可看当时的画面局部。有争议的弃牌可点「复核座位」或「比较候选」，再展开「查看整桌位置」。来源不明的候选单独提示。出现「局面变化」后，点「对照画面」核对同编号的移牌。只确认张数变化时，点「核对移牌」比较两个分别观察到的位置。程序会等待上一帧完成再继续，负载高时慢于录像原速。需要逐帧结果时用下方命令行。

网页按比例缩放到最长边不超过 1920 像素。只有当前帧以 JPEG 形式交给 127.0.0.1 本机服务，默认不保存。清空后会停止播放、释放文件、撤销请求并清除结果。仅在全员同意、无赌注场景使用，不将真人画面放入仓库。服务不随开机启动，可用 `launchctl remove local.mingju.tiles.$UID` 停止 V14，用 `launchctl remove local.mingju.tiles.v15c.$UID` 停止 V15C。

## 命令行

下列旧版命令保留 V01–V05 行为。需要蓝背识别和跨帧记忆请使用 [V15 命令](V15.md)。以下命令在仓库根目录执行。单帧检测只需要 Python、NumPy 与 OpenCV。网页和跨帧追踪还需要 SciPy，实测 1.18.1。实测 Python 3.12、numpy 2.5.5、opencv-python-headless 5.1.0.95，无需安装 PyTorch、下载权重或联网。网页也可直接运行 `.venv/bin/python -B brain/vision/tiles/web.py`。

```sh
V=brain/vision/tiles
.venv/bin/python -B "$V/predict.py" "$V/web/example.jpg"
.venv/bin/python -B "$V/predict.py" outputs/virtual-table/runs/0f5ba52814084baa/video.mp4 --interval 1 -o build/tiles.jsonl
.venv/bin/python -B brain/tests/test_tiles.py
```

输出文件须为新文件。每行是一帧，包含原始帧号、毫秒、像素尺寸和检测列表。`--interval 5 --limit 20` 表示每五帧取一帧，最多输出二十帧。可直接传入本地图片或视频。推理只读该文件与两个模型，旁边的局面、初始牌墙、座位、镜头及标注文件均不参与。

| 字段 | 含义 |
|---|---|
| quad | 四个投影角点，原点在左上，顺着轮廓排列，起点不保证是字形左上角 |
| score | 检测中心分数。不同于牌面分类分数 |
| surface | face 为正面，back 为背面 |
| state | clear、occluded、truncated、small、uncertain 分别表示清晰、疑似遮挡、出画、像素过少、分类存疑 |
| code | W1–W9 万，B1–B9 筒，T1–T9 条。背面与未确认项为 null |
| confidence | 分类分数，未送入分类器时为 null。两项分数均未校准 |

上述 `predict.py` 只输出单帧检测。分座和连续追踪使用 [track.py](track.py)，见[操作说明](TRACKING.md)。不要把相邻帧的输出相加，也不要直接将识别列表作为玩家视角提交给策略。[五行练习原型](../README.md)仍可手工确认并计算牌效。

## V01 数据集重建

使用[摄影台环境](../../virtual/README.md)准备 Blender、人物、字体和区域裁判。使用 macOS、Blender 5.2 Metal 与项目两套牌面。纹样写入 build/virtual，数据集须指定新目录，停止时保留已完成文件。生成器先逐步核对全部模拟对局，再以四采样渲染选中的独立时刻，渲染帧通过内存管道交给数据集脚本，不生成整盘视频。

```sh
V=brain/vision/tiles
.venv/bin/python -B brain/virtual/patterns.py
.venv/bin/python -B "$V/dataset.py" build/tiles-data --seed 42100 --count 30 --frames 18 --workers 2
.venv/bin/python -B "$V/check_data.py" build/tiles-data
```

每六副牌墙中抽四副训练、一副开发验证、一副最终测试。先用整副 108 张牌顺序的 SHA-256 前八位十六进制数对 10 取余，0–6 为训练、7–8 为验证、9 为测试，仅按分组补齐配额。机位、亮度、运动、房间、牌具、规则、相邻帧与衍生画面均不能改变一副牌墙的分组。每次修改实验方案要保留此前已使用过的牌墙记录。主批配置见[清单](../../evidence/vision-tiles/manifest.json)。

每个分组的 JSONL 保存时刻、原图摘要、正背面、投影四角与可见点数。每张牌取 8×10 个内缩点，完全不可见或只露窄边时不输出实例。仅当正面 80 点都入画、至少 64 点可见且面积不小于 320 平方像素时标注牌名。可见性由几何遮挡估计，强光和模糊下仍可能看不清。清单中的照片指纹只用于校验本批内容，GPU 重渲染允许细微像素差异。

默认保存 JPEG 前检查 16 GiB 可用空间。可加 `--memory`，只保存标注和清单，图像保留于该进程内存。显示 ready for training 后在另一终端使用相同目录。空间充足后可运行 `check_data.py 目录 --save` 持久化，再用 `dataset.py 目录 --stop` 释放内存。没有保存时结束进程会丢失图片。

## V02 和 V03 复现

训练额外需要 torch 2.16.0、onnx 1.19.1 及依赖。本次在仓库根目录设置了 `export PYTHONPATH="$PWD/build/lab/lib/python3.12/site-packages:$PWD/build/v123/onnx"` 复用本机训练依赖。使用已安装上述依赖的独立 Python 环境时无需设置。Apple Silicon 自动选用 MPS，否则使用 CPU。按下面的顺序复现，在独立目录输出开发模型，保留交付权重。检测与分类使用独立的卷积网络。

```sh
V=brain/vision/tiles
mkdir -p build/tiles-models
.venv/bin/python -B "$V/train_finder.py" build/tiles-data build/tiles-models/finder.onnx --steps 5600
.venv/bin/python -B "$V/train_faces.py" build/tiles-models/faces.onnx --data build/tiles-data --steps 3300
.venv/bin/python -B "$V/evaluate.py" build/tiles-data --finder build/tiles-models/finder.onnx --faces build/tiles-models/faces.onnx --output build/tiles-models/validation.json
```

- 定位模型在原图上输出中心热图、四角偏移、表面及可见性。四角损失允许循环置换起点。训练时改变缩放、取景、旋转、光晕和模糊，推理按检测到的四角做透视校正。
- 识别模型使用两套牌具的 54 张原始纹样及训练场景的正面裁片，另有一类拒答样本。模拟先模糊后展开的斜拍画面、局部反光和定位误差。推理合并四个朝向的分类输出。
- 导出后在相同输入下逐元素比较 PyTorch 与 OpenCV DNN，检查 ONNX 可运行性。验证集可用于选择阈值。测试集只用于冻结版本复核，不参与模型和阈值选择。
- 评测按四边形交并比不低于 0.5 做一对一匹配。匹配时不查看牌名。按图输出错误可加 `--errors 新文件.jsonl`。旋转、模糊和反光压力测试分别使用 `--stress rotate`、`--stress blur` 和 `--stress glare`。

## 冻结版本与复核

当前检测合并最长边为 1152 和旋转 180° 后最长边为 1056 的两次定位。检测分数下限 0.50，分类分数下限 0.88。若轮廓略有出画，但向中心收缩至原尺寸的 90% 后仍完全在画内，要求至少 0.96 才能报告牌名。输出中 `border` 为 true 表示投影触边，应优先核对。出画超过该范围一律拒答。

首批测试发现白边出画引起拒答。调整判定后，原图组只作为回归。下列命令复现 12 副新牌墙的独立测试。模型和阈值须保持冻结。原图和三组压力复测共用同一批场景。

```sh
V=brain/vision/tiles
shasum -a 256 -c brain/evidence/vision-tiles/frozen.sha256
.venv/bin/python -B "$V/dataset.py" build/tiles-confirm --seed 97100 --test-only --count 12 --frames 16 --workers 2
.venv/bin/python -B "$V/check_data.py" build/tiles-confirm
for mode in none rotate blur glare; do
  .venv/bin/python -B "$V/evaluate.py" build/tiles-confirm --group test --stress "$mode" --output "build/tiles-$mode.json"
done
```

已有摄影台视频可用以下命令逐帧核对。第二步使用答案定位弃牌出现的位置和时刻，检查第一步保存的识别框与牌名。该核对无法证明可以自动找到弃牌事件。

```sh
V=brain/vision/tiles
.venv/bin/python -B "$V/evaluate.py" build/tiles-data --clips outputs/virtual-table/runs --output build/video-report.json --errors build/video-details.jsonl
.venv/bin/python -B "$V/discard_windows.py" outputs/virtual-table/runs build/video-details.jsonl
```

浏览器测试使用 Playwright 和 Chromium。启动本地服务后运行 `node brain/tests/tiles_ui.cjs http://127.0.0.1:8779 视频路径`，可设置 `CHROMIUM` 指向浏览器。若 8779 正由先前版本服务占用，使用启动器实际输出的端口。
