[随机生成新牌局、片段与整盘导出](STUDIO.md) · [打开本机摄影台](http://127.0.0.1:8778/)

# 长沙碰九万 · 佩戴视角样片

这次只交付 [需求第 24 项](../../.scratch/virtual-table/spec.md)的 15 秒样片。观看 [changsha.mp4](../../outputs/virtual-table/changsha.mp4)。视频静音，连续 450 帧，没有插值补帧、片头或答案叠加。识别程序只读 MP4，其余文件仅供评测。

## 观察顺序

| 视频时间 | 佩戴者与牌桌 | 可核对的内容 |
|---|---|---|
| 0–4.20 秒 | 东家低头看手牌，抬头看西家，再向左转头 | 一开始有 13 张手牌，其中两张九万。抬头时自己的手牌出画 |
| 4.20–5.39 秒 | 北家拿起并打出九万 | 第 49 号牌从背面对着镜头翻至正面朝上，随后滑动一小段 |
| 6.74–10.23 秒 | 东家取走北家打出的九万，再放倒自己的两张九万 | 已经被取走的第 49 号牌不再计入北家牌河。第 10、11、49 号牌在东家副露区相邻 |
| 11.64–12.83 秒 | 东家拿起并打出九条 | 第 5 号牌进入东家牌河，十张手牌留在面前 |
| 13.05–15 秒 | 九条停稳，视线回到手牌 | 可检查一副碰牌、自己的弃牌和手牌张数 |

选用[现有长沙开发牌谱](../fixtures/regional/cs.json)第 7 至 10 步。四个检查点逐席与 C++ 地方裁判重放结果核对。人物、桌面摆放、具体同牌编号、时间与动作由本样片设定。项目内的视觉原型尚未用于计算该场景的识别率。

## 重做与校验

在仓库根目录运行。当前使用 macOS、Blender 5.2 Metal、FFmpeg 和带 NumPy、Pillow、OpenCV 的 Python 环境。牌面复用概念片的 macOS 字体和绘制脚本。首次准备人物数据时需要网络，压缩包留在 build/virtual/assets 后可离线重做。预备脚本只取资产数据，不启用 Blender 插件。

```sh
.venv/bin/python brain/virtual/prepare.py
.venv/bin/python brain/virtual/sample.py
blender -b --factory-startup --python-exit-code 1 -P brain/virtual/labels.py
blender -b --factory-startup --python-exit-code 1 -P brain/virtual/contact.py
cmake -S brain -B build/virtual/judge -DCMAKE_BUILD_TYPE=Release
cmake --build build/virtual/judge --target region_exam --parallel 4
.venv/bin/python -B brain/virtual/verify.py build/virtual/judge/region_exam
```

已有兼容的 region_exam 时可直接传其路径。本次核对使用 build/b13/region_exam。sample.py 每段渲染 30 帧，校验编码文件后再清理该段原帧。重复运行会从当前版本的未完成段继续，保留 15 GiB 磁盘余量。更改场景后应重新生成标注并复验视频。若只需复查关键机位，可执行下面的命令。

```sh
SIZE=40 SAMPLES=4 TAKE=review FRAMES=0,72,126,170,215,310,430 blender -b --factory-startup --python-exit-code 1 -P brain/virtual/scene.py
```

## 答案与边界

- [events.json](../../outputs/virtual-table/events.json) 列出镜头、规则、座位和事件时间。时刻对应本样片的动作起止，滑动到完全停稳可以稍晚。W、B、T 对应万、筒、条。
- [frames.jsonl](../../outputs/virtual-table/frames.jsonl) 每行一帧，序号从 0 开始。每张牌按初始牌墙下标标识，座位 0–3 为东南西北，−1 为牌墙。世界坐标以厘米计，牌心和绕 X、Z 的弧度角对应本帧几何。表面四角投影以左上角为原点，出画坐标允许越界。相机内参为通用模拟值。
- 画面可见性按朝向相机的宽面取 8×10 个内缩采样点。in_frame 为画面内点数，visible 为经遮挡检测后仍可见的点数。occluded_ratio 按画面内点数计算，完全出画时为 null。surface 为 back 时只能看到牌背。反光、模糊及可辨认程度需要另行评价。答案包含裁判私有信息，应和视频输入分开存取。
- [verification.json](../../outputs/virtual-table/verification.json) 汇总实际解码、时间、张数、区域、刚性牌体包围盒与抓握检查。contact.py 使用圆角长方体和手部网格顶点估计每次抓握的最近距离。几何检查不覆盖整个人体自碰撞、关节受力或皮肤真实变形。
- 样片只固定使用四人、一个房间、一套 42 毫米牌具和一条动作时间线。为了避免佩戴者面部挡住相机，佩戴者自己的头部不参与本机位成像。未露正面的一条未画幺鸡。其余整盘和批量功能等待本次样片反馈。

## 素材

[MPFB 基础数据及许可](https://github.com/makehumancommunity/mpfb2/blob/master/LICENSE.md)提供人体、形态、关节和权重，数据版本为 30c159e4632ce72a6c0c6ec9650987cf432608cc。[MakeHuman 系统素材](https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html)提供皮肤、眼睛、眉毛、发型和服装。本机核对了素材包目录中每个条目的 CC0 标示，未打包插件代码。桌面、室内陈设、眼镜、动作和牌面由项目脚本构建。

另按逐帧标注在实际解码画面上做牌面投影核对。筛选 80 个采样点全部可见、投影面积至少 1200 平方像素的正面，按四角展开后与已知图案计算归一化相关系数。这项检查用于发现机位投影错误与标注错帧，使用了已知答案，不能作为识别成绩。
