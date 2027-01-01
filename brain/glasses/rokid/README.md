# Rokid Glasses 2 探针

在仓库根目录、同一终端执行。构建依赖本地 `build/android/env.sh` 配置的 Android 和 Kotlin 工具链、JDK、zip 和 Python 3.9+。接收端还需 `ffmpeg` 和 `ffprobe`。

## 构建

默认输出到 `build/rokid-probe/`。以下示例另设输出目录，保留原目录。每个输出目录首次构建时生成本地调试签名 `debug.jks`，后续复用。覆盖安装需要与已安装版本签名一致。

```sh
export MINGJU_ROKID_OUT="$PWD/build/rokid-probe-local"
brain/glasses/rokid/build.sh
```

## 无线 ADB 安装

电脑和眼镜接入同一可信局域网，在眼镜上开启无线调试。将 `ROKID_HOST` 设为眼镜 IP，`ADB_PORT` 设为无线调试页的连接端口。首次配对时另设配对页的 `PAIR_PORT`，按提示输入配对码。已配对可跳过第一行。

```sh
adb pair "${ROKID_HOST}:${PAIR_PORT}"
DEVICE="${ROKID_HOST}:${ADB_PORT}"
adb connect "$DEVICE"
adb -s "$DEVICE" install -r "$MINGJU_ROKID_OUT/rokid-probe.apk"
adb -s "$DEVICE" shell pm grant com.mingju.rokidprobe android.permission.CAMERA
```

## 4:3 推流与 HUD 测时

启动 1920×1440 H.264 推流，目标 10 fps、4 Mbps。眼镜监听视频 TCP 18888 和 HUD TCP 18889，视频客户端接入后计时 30 秒。

```sh
adb -s "$DEVICE" shell am start -n com.mingju.rokidprobe/.ProbeActivity \
  --es mode stream --ei width 1920 --ei height 1440 --ei fps 10 \
  --ei bitrate 4000000 --ei duration 30 --ei port 18888 --ei hud_port 18889
```

每次启动后立即选一条命令执行。换测另一项时先重新启动推流。

```sh
# 仅接收视频
python3 brain/glasses/rokid/receive_stream.py "$ROKID_HOST" 18888 "$MINGJU_ROKID_OUT/stream"

# 接收视频，同时测试中文提示显示、清屏和电量查询
python3 brain/glasses/rokid/test_hud_and_stream.py "$ROKID_HOST" 18888 18889 "$MINGJU_ROKID_OUT/hud"
```

接收端报告帧率、码率和抖动，并在指定目录保存 `stream.h264`、`stream.mp4` 和 `stream_frame.jpg`。HUD 的 `RTT` 是命令往返耗时，`SHOW` 和 `CLEAR` 回执末项为眼镜端收到命令至 UI 线程更新的毫秒数，不含实际亮屏等待时间。

[查看 Rokid Glasses 2 实测记录](../../../brain/evidence/rokid-glasses-2/README.md)
