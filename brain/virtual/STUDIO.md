# 牌局摄影台

[本机打开](http://127.0.0.1:8778/) · [双击启动](../../打开虚拟牌局.command) · [拍摄要求](../../.scratch/virtual-table/spec.md) · [原始样片与素材来源](README.md)

在这台 Mac 上双击项目根目录的「打开虚拟牌局.command」。它检查本机 8778 端口，按需用当前登录会话的 launchd 启动本地工作台。没有设置开机自启。竞技场顶部也有「虚拟牌局」入口。关闭标签页不会终止渲染。确需停止服务时请先暂停任务，再执行 `launchctl remove local.mingju.virtual.$UID`。

## 第一次生成

1. 默认用长沙新版和四名 CS2 玩家模拟。可在同一副牌墙上改用竞技场阵容（CS2、B10、基础、B11）、四家 B11 或四家 B14。长沙经典 v1 和四川血战到底沿用四家 B11。点击「随机新一盘」重新洗牌。画面先定位到佩戴者吃碰杠或打牌附近。
2. 拖动时间轴或选择关键动作。「从当前开始」截取片段，也可以「选整盘」。预览只显示简化几何与牌面，导出视频才渲染人物和环境。
3. 初次可先选 720p、15 帧/秒，导出 10 秒。1080p 默认每秒 30 帧。试片档为 768×432、每秒 8 帧。生成进度按实际渲染帧数更新，编码和标注校验完成后可播放和下载。
4. 记录保存在 [本机任务目录](../../outputs/virtual-table/runs)。界面显示最近 100 项。每次导出单独建目录，同一台机器串行渲染。分段校验通过才清理对应 JPEG。空间不足时暂停，预留 15 GiB。

| 想做的事 | 操作 |
|---|---|
| 全新牌局 | 随机新一盘，保留玩法、观察座位和摆放档，重新抽取牌墙、人物、房间、牌具、光照、动作和镜头 |
| 相同牌局的不同动作 | 同一盘换动作。改变出手节奏、停顿、轨迹和落点，保留裁判的决定 |
| 固定动作，只改变视角 | 展开复现与人物设置，点击只换镜头。也可直接改光照 |
| 还原历史视频 | 导出记录中点击复现，采用当时保存的完整时间线和截取范围。生成设置可复用，跨设备像素不保证完全相同 |
| 批量生成 | 网页填写 1–20 盘，第一盘使用当前预览，其余重新洗牌和选人，继承指定场景、牌具和光照 |
| 使用指定牌谱 | 导入明局获准用于开发的单盘 JSON。裁判核对桌规、牌序、每步选择和结算。只导入牌谱时允许重新生成动作 |

## 命令行

在仓库根目录使用本地 Python 虚拟环境。需要 Blender Metal、FFmpeg、FFprobe、NumPy、Pillow、OpenCV。首次准备资产与构建裁判见[样片复现说明](README.md)。运行 `build/virtual/judge/region_exam --policies` 应包含 `CS2`。也可使用竞技场在 `build/cs2-live` 下构建的新版裁判。本机已准备好，运行时不必访问外网。

```sh
.venv/bin/python brain/virtual/generate.py --rule cs-v2 --quality small --length 10
.venv/bin/python brain/virtual/generate.py --rule cs-v2 --policy mixed --seed 40 --plan-only
.venv/bin/python brain/virtual/generate.py --rule cs-v1 --seed 40 --plan-only
.venv/bin/python brain/virtual/generate.py --rule sc --count 2 --length 0 --quality full
.venv/bin/python brain/virtual/generate.py --rule cs --seed 74 --motion 121 --camera 56 --visual 70 --room club --light day --style jade --start 143 --length 10 --quality small
.venv/bin/python brain/virtual/generate.py --record brain/fixtures/regional/sc.json --plan-only
```

新局省略玩法或传入 `--rule cs` 时使用 `cs-v2`。导入牌谱沿用原版本、牌墙和每一步选择，核对结算后再拍摄。视觉基准的旧生成脚本通过 `build_legacy` 保持原桌规。未填的种子独立随机。依次用 seed、motion、camera、visual 固定洗牌、表演、机位和人物。座位参数 seat 为 0–3，依次对应东南西北。命令行 length 为 0 时从开局到结束，指定 start 后则从该秒到结束。用 `--resume 任务编号` 继续同一个目录的渲染。

## 评测文件

只把 video.mp4 交给待测识别程序。plan.json 和 record.json 含有私有信息。events.json 保存动作、源时间和相对片段的时间，跨片段边缘的动作允许负起点或超出片尾的终点。frames.jsonl 每行覆盖 108 张牌，含视频时间 t_ms、源时间 game_time 和 8×10 点几何可见性，字段见[原样片说明](README.md)。同一牌墙的不同表演、光照和裁剪必须放在同一数据集。

以下核查可在命令行按需使用。假设 JOB 指向一次完整导出的目录。

```sh
JOB=outputs/virtual-table/runs/0f5ba52814084baa
.venv/bin/python -B brain/virtual/audit.py "$JOB"
.venv/bin/python brain/virtual/sensor.py "$JOB" --drop .06 --blur .28 --exposure .35 --crf 28
blender -b --factory-startup --python-exit-code 1 -P brain/virtual/layers.py -- "$JOB" --frames 80
.venv/bin/python -B brain/virtual/test_generate.py
```

- audit.py 解码成片，核对时长、帧号、轨迹、时间戳和牌的唯一性。可附加 `--predictions predictions.json` 评测弃牌。预测为按报告顺序排列的数组，例如 `[{"seat":3,"code":"B8","time":3.54}]`，time 为相对视频开头的秒数。以出牌者及落桌前后 1.5 秒内最近一次弃牌对齐。落地后至被取走或 1.5 秒内，有至少两帧露出正面 64 个采样点且投影不少于 320 平方像素才计入清晰分母。单列未见、需复核、重复、错序、错误、漏记和可能推断。此工具只覆盖弃牌，尚未评价完整牌局恢复或识别模型的真实准确率。
- sensor.py 另存压缩、镜头运动方向模糊、曝光和丢帧试片，丢帧时保持上一帧并在标注中登记原帧号。参数用于压力测试，未经实机标定。
- layers.py 输出多层 EXR，Object Index 为牌号加一，0 表示其他物体。Depth 使用场景厘米单位。按帧号列表或 all 生成，体积较大。
- 现阶段人物的抓取、理牌和多人响应按预设路径与关节约束驱动。抓牌成组移动，部分转身、伸手和整理过程仍可能出现僵硬或局部穿插。模拟场景不提供实际眼镜识别率或时延的证据。
