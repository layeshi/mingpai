# 在视频中核对牌桌区域与实体牌

[打开本机识别页](http://127.0.0.1:8779/) · [样例视频和逐帧输出](../../../outputs/tracking/tracking-samples.zip) · [测试报告](../../evidence/tracking/README.md)

## 第一次使用

1. 双击 [打开牌面识别.command](../../../打开牌面识别.command)，选择「打开图片或录像」。可从样例包的 video 目录选择 MP4，只需录像本身。
2. 以摄像头所在座位为本人。牌桌右侧数字表示当前画面中的可见张数，点击本人手牌、某家牌河、副露或牌墙可筛选，点击「全部」取消筛选。空白区域没有可靠观测。
3. 点击「连续识别」，再勾选「编号」。点击一张牌，查看其编号、当前区域、放大局部和近期屏幕轨迹。黄线会随转头变化，牌离开画面时不补画路径。身份续接可能有误，尤其是手挡住多张同牌时。
4. 「候选弃牌」显示相对座位、牌名、跟踪编号及观察到的时间。画面开头的牌河只建立快照。候选不能作为完整牌谱或实战建议。
5. [V11](V11.md) 可对照有争议的座位与单帧候选，展开「查看整桌位置」看标圈。来源未确认的牌不计入弃牌。沿用 [V10](V10.md) 对快速报出的候选弃牌提供「核对两帧」，换号处标出原编号。沿用 [V09](V09.md) 的「局面变化」会单列确认过的牌河到副露转移，点「对照画面」查看前后局部。看不清开局手牌时会提示等待重新确认。
6. [V12](V12.md) 在「记忆局面」按座位标明吃、碰、杠，保留每张的实际观测时间。提示读数有分歧时，先看「局面变化」中的两种读数，再点牌核对历史画面。
7. [V13](V13.md) 在「局面变化」提供移牌、换号、本人手牌扣减及原座位的对照画面。出现「对照原位置」时可核查同一位置的牌是否重新入镜。连续翻牌可能触发「核对翻牌」。
8. [V14](V14.md) 在弃牌上标出「保留」，点击查看上次看清的时间。在「局面变化」中点「核对保留依据」和「看下一次出牌」检查来源。两张同名牌可点「核对两张同名牌」。暂停时请等当前帧完成后再导出。
9. 双击[试用 V15](../../../试用V15牌面识别.command)，参照[操作说明](V15.md)，可在「局面变化」查看取牌依据，比对副露与手牌、同席位置和原牌河冲突读数。点「比对报出座位」可复核接收副露后的候选弃牌。第二轮版本 V15B 可点「查看接收方」对照从牌河移出的牌，点「核对转头后落点」查看等待复核的座位。V15C 还可比对两排位置，核对相邻的顺子与刻子。
10. 「导出本帧 JSON」保存当前观测。「导出追踪记录」保存当前连续段最近 1,200 次分析，每帧一行。移动进度条、切换文件或清空前先导出。页面显示最近 100 次候选弃牌。网页默认按 0.1 秒的录像时间推进，[V15](V15.md)、[V14](V14.md)、[V13](V13.md)、[V12](V12.md)、[V11](V11.md)、[V10](V10.md)、[V09](V09.md) 和 [V08](V08.md) 可选 0.2 秒，低帧率录像可能重复取到同一画面。需要每个源帧时使用命令行。

本机服务只监听 127.0.0.1。上传的当前帧在内存中分析，服务端最多保留八段会话的上一帧缩略图、跟踪状态及已见牌记录，清空或约 90 秒无请求后释放。客户端保留可供导出的观测，清空会移除。实桌仅限全员知情同意、无赌注练习。

## 命令行

使用 Python 3.12、NumPy、OpenCV 和 SciPy，版本见[运行说明](README.md)。图片与视频共用入口，输入程序不读取摄影台标注、牌墙或随机种子。

```sh
V=brain/vision/tiles
.venv/bin/python -B "$V/track.py" "$V/web/example.jpg"
.venv/bin/python -B "$V/track.py" outputs/virtual-table/runs/09be7ef31a774677/video.mp4 -o build/track-example.jsonl
.venv/bin/python -B brain/tests/test_tracking.py
```

默认每帧处理，输出须为新文件。每行保留帧号、毫秒时间、像素尺寸、连续段 segment 和是否重置 reset。增大 `--interval` 会减少观测，前后间隔超过 700 毫秒将另起一段。

| 输出 | 解释 |
|---|---|
| tiles[].zone | hand 手牌、river 牌河、meld 副露、wall 牌墙、moving 移动中、unknown 待核对 |
| tiles[].seat | 0 本人、1 右家、2 对家、3 左家。牌墙、移动中和不确定的座位为空。绝对方位无法仅从画面确定 |
| tiles[].id / seen | 跟踪编号及已观察次数。编号只在同一输入的连续段内解释，与裁判的牌墙下标无关 |
| tiles[].status | new、matched、moving、recovered 分别表示新出现、延续、移动、重新找到。inferred_link 为真时表示尝试按来源续接，region_conflict 表示跳过与历史冲突的动作 |
| groups | 按当前区域、座位汇总可见编号、张数、可靠牌名数和牌种计数。暂时消失的记录不参与汇总。牌背、他家手牌和仅有手指夹持证据的目标不报牌名 |
| changes | 本帧新增的区域变化 transfer 和候选弃牌 discard。可能共同指向同一编号，不能把两条变化当作两张牌 |
| overlap_suppressed | 因同区域遮挡牌背高度重合而从当前计数中排除的候选数。可能少算真实重叠的牌 |

## 实现与复现

区域模型以各牌的归一化位置、四角形状和正背特征为输入，汇总同帧所有检测的上下文，输出区域和相对座位。训练使用 V01 训练场景的相机投影与实际检测框配对。每张图额外改变 36 次模拟机位，全部留在原分组。运行时只用画面检测，无需相机位姿或座位参数。

追踪器用前后向光流估计相机运动，转动幅度较大时用特征点匹配复核。根据运动补偿后的距离、速度、尺寸、正背和已观察牌名做一对一分配。跟踪状态最多保留 3.5 秒，且只从最近消失的候选中尝试跨区域续接。手持检测补充模型每帧最多新增一个待核对框。对未看到的动作不补写时序，失去可靠配准时另起一段。牌河或副露短时跳回手牌的冲突保留在原始检测中，不把它再次记为打出。

先按 [V01](README.md) 重建训练数据和摄影台环境。以下训练另需 PyTorch、ONNX。运行目录应为新目录。已有主批数据也可直接解压使用。

```sh
V=brain/vision/tiles
D=build/reproduce-tracking
mkdir -p "$D"
.venv/bin/python -B "$V/region_data.py" build/tiles-data train "$D/train"
.venv/bin/python -B "$V/train_regions.py" "$D/train" "$D/regions.npz"
.venv/bin/python -B "$V/motion_samples.py" build/tiles-data "$D/grip.npz"
.venv/bin/python -B "$V/train_motion.py" "$D/grip.npz" "$D/motion.onnx"
```

以下核对仓库中的交付权重，重建录像需要 Blender。先生成图像与独立答案，再向推理程序只传 MP4，最后在另一进程中核对答案。

```sh
V=brain/vision/tiles
D=build/reproduce-tracking
mkdir -p "$D/pred"
.venv/bin/python -B "$V/region_data.py" build/tiles-confirm test "$D/stills"
.venv/bin/python -B "$V/score_tracks.py" "$D/stills.json" --out "$D/stills-report.json"
.venv/bin/python -B "$V/confirm_tracking.py" "$D/clips"
for path in "$D"/clips/*/video.mp4; do
  id=$(basename "$(dirname "$path")")
  .venv/bin/python -B "$V/track.py" "$path" -o "$D/pred/$id.jsonl"
done
.venv/bin/python -B "$V/score_tracks.py" "$D/clips" --predictions "$D/pred" --out "$D/report.json"
.venv/bin/python -B "$V/check_tracking.py" "$D/clips" "$D/pred" "$D/report.json" "$D/samples.zip"
```

使用 Playwright 和 Chromium 核对网页时，启动本机服务后执行 `node brain/tests/tracking_ui.cjs http://127.0.0.1:8779 outputs/virtual-table/runs/09be7ef31a774677/video.mp4`。可用 CHROMIUM 选择本机浏览器。
