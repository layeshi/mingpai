# 明局 · AI 陪打 v1.2

在 Mac 上双击项目根目录的 [打开 AI 陪打.command](../../../打开%20AI%20陪打.command)。启动器优先复用本地服务，首次从 8826 至 8835 中选择可用端口，仅监听 127.0.0.1。终端加 `--server-only` 可只启动并输出地址。

## 第一次使用

1. 打开后默认停在第一盘吃牌后的一手。镜片上显示「打 九筒」，下方同一张手牌也会抬起。点播放或按空格继续。
2. 打开「遇提示暂停」，用上一条、下一条或陪打记录定位弃牌与响应。进度条黄点表示提示。用方向键逐帧查看，点左下角回转箭头从头播放。
3. 选择「遮挡与补看」，从补看提示继续播放，随后可看到手牌修正。其余两盘可观察多种合法响应、转头与副露。
4. 点击「实时识别」，从发牌开始在本机重新计算。第一盘约 26 秒时出现第一次弃牌建议。实时模式可回看已生成的帧。暂停后最多完成已发出的一帧，恢复播放后再显示。切换牌局会重启识别，一次只计算一路。

「可吃」「可碰」等列出可选动作，不代表最优策略。镜片提示为画面模拟。所有样例均为已有的长沙 cs-v1 合成录像，使用 V24 视觉、V23 副露与动作网络和 B10 决策。没有接入摄像头、实体眼镜或 CS2。录像中的人继续执行原来的选择。

## 两种数据来源

- **识别回放**使用本机事先逐帧计算并保存的 JPEG 和因果识别结果，支持跳转与变速。
- **实时识别**仅从选中录像逐帧解码，调用同一条 V24 → CompanionEngine → B10 路径。浏览器每次请求下一帧，服务端校验会话和顺序。目标为 5 帧/秒，计算慢时播放随之变慢。界面耗时从本帧解码开始计至引擎返回，未含初次模型加载、图片编码、浏览器传输和显示。
- 两种模式均没有使用未来帧平滑。提示按画面帧计时，弃牌和补看最长 5 帧，响应最长 2 帧。动作变化或证据失效会提前撤下。已碰牌组出现第 4 张时，当前帧和之前两帧中的至少一帧都要看到 4 张才记为加杠。等待确认本人加杠期间暂停弃牌建议。
- 实时连续播放另设超时保护。从请求产生首条提示的画面开始，弃牌和补看最多 1 秒，响应最多 400 毫秒。下一帧迟迟不返回时仍会撤下镜片、手牌高亮和建议文字。已超时的提示可以通过记录回看。手动暂停会冻结画面，继续播放时重新检查有效期。

## 导出提示耗时

实时识别时点底部「导出提示耗时」保存本盘 JSON，切换牌局或重开后清空。每条记录的 `start` 为从 0 起算的帧号。时间字段采用本机 Unix 毫秒。按顺序记录浏览器请求 `requestedAt`、引擎返回 `generatedAt`、浏览器收到结果 `receivedAt`、更新页面 `displayedAt` 和撤销 `withdrawnAt`。如果已经过期，记录 `droppedAt`。手动单步或暂停时可能只有部分时间字段。

`lens` 记录首次更新页面时的镜片开关。更新页面的时刻包含手牌区提示，不能用来测量物理屏幕刷新、眼镜传输或人眼反应时间。比较速度时请关闭「遇提示暂停」，从头连续播放一盘。暂停期间经过的时间仍会计入时间戳差值。

## 本机资源与复算

实时识别依赖项目的 Python 虚拟环境、[四盘原片](source.py)、`build/companion/weights`、`build/v23/weights`、模型元数据、Regions 和 `build/v18/core/mingju_review`。本机 `build/companion/viewer` 内已有四份回放缓存及服务日志。上述 build 产物不随源码提交，清理前请保留。仅使用回放时不需要重新加载模型权重。

在项目根目录运行以下命令。第一行仅用于重新创建回放，约占 143 MiB，可加 `--clip table` 单独重建第一盘。

```sh
.venv/bin/python -B -m brain.vision.companion_viewer.source
.venv/bin/python -B -m unittest discover -s brain/tests -p 'test_companion*.py'
url=$(./打开\ AI\ 陪打.command --server-only)
NODE_PATH="$PWD/build/external-web/node_modules" LIVE_TEST=full node brain/tests/companion_viewer_ui.cjs "$url"
NODE_PATH="$PWD/build/external-web/node_modules" node brain/tests/companion_timing_ui.cjs "$url"
NODE_PATH="$PWD/build/external-web/node_modules" LIVE_TEST=timings node brain/tests/companion_viewer_ui.cjs "$url"
```

浏览器验证依赖本机 Chrome 与 Playwright。省略 `LIVE_TEST` 只检查回放交互。只有离线测试在生成结果后读取动作标注，核对落桌时是否仍有提示。结束本机服务可运行 `launchctl remove "local.mingju.companion.$UID.8826"`，端口以实际启动地址为准。

最后两行分别模拟传输卡顿、实测正常连续播放。参见[视觉回归记录与复算步骤](../../evidence/vision-companion-v1.2/README.md)。原始 v1 评测归档和四盘回放缓存均保留，体验新引擎请使用「实时识别」。
