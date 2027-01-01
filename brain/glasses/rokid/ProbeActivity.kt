package com.mingju.rokidprobe

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.graphics.Color
import android.graphics.ImageFormat
import android.graphics.Typeface
import android.hardware.camera2.*
import android.media.ImageReader
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.os.*
import android.util.Log
import android.util.Range
import android.util.TypedValue
import android.view.Gravity
import android.view.Surface
import android.view.View
import android.view.WindowManager
import android.widget.LinearLayout
import android.widget.TextView
import java.io.*
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class ProbeActivity : Activity() {
    companion object {
        private const val TAG = "MingjuRokidProbe"
    }

    private var cameraThread: HandlerThread? = null
    private var cameraHandler: Handler? = null
    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var previewReader: ImageReader? = null
    private var jpegReader: ImageReader? = null
    private var mediaCodec: MediaCodec? = null
    private var inputSurface: Surface? = null
    private var streamServer: ServerSocket? = null
    private var streamClient: Socket? = null
    private var hudServer: ServerSocket? = null
    private val running = AtomicBoolean(false)
    private var pendingIntent: Intent? = null

    private lateinit var primaryText: TextView
    private lateinit var secondaryText: TextView
    private lateinit var statusFooter: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setShowWhenLocked(true)
        setTurnScreenOn(true)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        // Pure black background = transparent on monochrome optical waveguide
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.BLACK)
            gravity = Gravity.CENTER_HORIZONTAL or Gravity.TOP
            setPadding(24, 36, 24, 16)
        }

        primaryText = TextView(this).apply {
            setTextColor(Color.rgb(0, 255, 80))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 38f)
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            text = ""
        }

        secondaryText = TextView(this).apply {
            setTextColor(Color.rgb(0, 230, 80))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 20f)
            gravity = Gravity.CENTER
            setPadding(0, 12, 0, 0)
            text = ""
        }

        statusFooter = TextView(this).apply {
            setTextColor(Color.rgb(0, 160, 60))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            gravity = Gravity.CENTER
            setPadding(0, 28, 0, 0)
            text = ""
        }

        root.addView(primaryText)
        root.addView(secondaryText)
        root.addView(statusFooter)
        setContentView(root)
        pendingIntent = intent
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        stopAll()
        pendingIntent = intent
    }

    override fun onResume() {
        super.onResume()
        val p = pendingIntent ?: return
        pendingIntent = null
        Handler(Looper.getMainLooper()).postDelayed({
            if (!isFinishing && !isDestroyed) {
                handleIntent(p)
            }
        }, 250)
    }

    override fun onDestroy() {
        stopAll()
        super.onDestroy()
    }

    private fun batteryStats(): Pair<Int, Double> {
        val intent = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val level = intent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val tenths = intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1) ?: -1
        return Pair(level, if (tenths >= 0) tenths / 10.0 else -1.0)
    }

    private fun setHud(primary: String, secondary: String, footer: String? = null) {
        runOnUiThread {
            primaryText.text = primary
            secondaryText.text = secondary
            if (footer != null) statusFooter.text = footer
            primaryText.visibility = if (primary.isEmpty()) View.INVISIBLE else View.VISIBLE
            secondaryText.visibility = if (secondary.isEmpty()) View.INVISIBLE else View.VISIBLE
        }
    }

    private fun clearHud() {
        setHud("", "", "")
    }

    private fun startHudServer(hudPort: Int) {
        val srv = ServerSocket().apply {
            reuseAddress = true
            bind(InetSocketAddress(hudPort))
        }
        hudServer = srv
        Thread({
            Log.i(TAG, "HUD_LISTENING port=$hudPort")
            while (running.get()) {
                try {
                    val sock = srv.accept()
                    sock.tcpNoDelay = true
                    Thread({
                        try {
                            val reader = BufferedReader(InputStreamReader(sock.getInputStream(), "UTF-8"))
                            val writer = BufferedWriter(OutputStreamWriter(sock.getOutputStream(), "UTF-8"))
                            var line: String? = reader.readLine()
                            while (line != null && running.get()) {
                                val tRecvNs = SystemClock.elapsedRealtimeNanos()
                                val parts = line.split("|")
                                when (parts[0].uppercase()) {
                                    "SHOW" -> {
                                        val p = parts.getOrNull(1) ?: ""
                                        val s = parts.getOrNull(2) ?: ""
                                        val f = parts.getOrNull(3) ?: ""
                                        val latch = java.util.concurrent.CountDownLatch(1)
                                        var uiDoneNs = tRecvNs
                                        runOnUiThread {
                                            primaryText.text = p
                                            secondaryText.text = s
                                            statusFooter.text = f
                                            primaryText.visibility = if (p.isEmpty()) View.INVISIBLE else View.VISIBLE
                                            secondaryText.visibility = if (s.isEmpty()) View.INVISIBLE else View.VISIBLE
                                            primaryText.invalidate()
                                            uiDoneNs = SystemClock.elapsedRealtimeNanos()
                                            latch.countDown()
                                        }
                                        latch.await(1, java.util.concurrent.TimeUnit.SECONDS)
                                        val uiMs = (uiDoneNs - tRecvNs) / 1e6
                                        Log.i(TAG, "HUD_SHOW primary='$p' secondary='$s' ui_ms=${"%.2f".format(uiMs)}")
                                        writer.write("ACK|SHOW|${"%.2f".format(uiMs)}\n")
                                        writer.flush()
                                    }
                                    "CLEAR" -> {
                                        val latch = java.util.concurrent.CountDownLatch(1)
                                        var uiDoneNs = tRecvNs
                                        runOnUiThread {
                                            primaryText.text = ""
                                            secondaryText.text = ""
                                            statusFooter.text = ""
                                            primaryText.visibility = View.INVISIBLE
                                            secondaryText.visibility = View.INVISIBLE
                                            primaryText.invalidate()
                                            uiDoneNs = SystemClock.elapsedRealtimeNanos()
                                            latch.countDown()
                                        }
                                        latch.await(1, java.util.concurrent.TimeUnit.SECONDS)
                                        val uiMs = (uiDoneNs - tRecvNs) / 1e6
                                        Log.i(TAG, "HUD_CLEAR ui_ms=${"%.2f".format(uiMs)}")
                                        writer.write("ACK|CLEAR|${"%.2f".format(uiMs)}\n")
                                        writer.flush()
                                    }
                                    "BATTERY" -> {
                                        val (lvl, temp) = batteryStats()
                                        writer.write("ACK|BATTERY|$lvl|${"%.1f".format(temp)}\n")
                                        writer.flush()
                                    }
                                    "STOP" -> {
                                        clearHud()
                                        writer.write("ACK|STOP\n")
                                        writer.flush()
                                        stopAll()
                                        runOnUiThread { finish() }
                                        break
                                    }
                                }
                                line = reader.readLine()
                            }
                        } catch (e: Exception) {
                            Log.i(TAG, "HUD_CLIENT_CLOSED: ${e.message}")
                        } finally {
                            try { sock.close() } catch (_: Throwable) {}
                        }
                    }, "HudClient").start()
                } catch (e: Exception) {
                    if (running.get()) Log.w(TAG, "HUD_ACCEPT_ERR: ${e.message}")
                    break
                }
            }
        }, "HudServer").start()
    }

    private fun handleIntent(intent: Intent) {
        val mode = intent.getStringExtra("mode") ?: "stream"
        val width = intent.getIntExtra("width", 1920)
        val height = intent.getIntExtra("height", 1440)
        val fps = intent.getIntExtra("fps", 10)
        val bitrate = intent.getIntExtra("bitrate", 4_000_000)
        val durationSec = intent.getIntExtra("duration", 30)
        val port = intent.getIntExtra("port", 18888)
        val hudPort = intent.getIntExtra("hud_port", 18889)
        val outName = intent.getStringExtra("out") ?: "snap_${width}x${height}.jpg"

        running.set(true)
        val (lvl, temp) = batteryStats()
        Log.i(TAG, "START mode=$mode ${width}x${height} fps=$fps br=$bitrate dur=${durationSec}s bat=${lvl}% temp=${temp}C")

        if (mode == "hud") {
            startHudServer(hudPort)
            setHud("明局 HUD 就绪", "等待指令...", "480x380")
            return
        }

        cameraThread = HandlerThread("CameraProbe").apply { start() }
        cameraHandler = Handler(cameraThread!!.looper)

        if (mode == "stream") {
            startHudServer(hudPort)
        }

        val mgr = getSystemService(Context.CAMERA_SERVICE) as CameraManager
        try {
            mgr.openCamera("0", object : CameraDevice.StateCallback() {
                override fun onOpened(camera: CameraDevice) {
                    cameraDevice = camera
                    if (mode == "stream") {
                        startStream(camera, width, height, fps, bitrate, durationSec, port)
                    } else {
                        startSnapshot(camera, width, height, outName)
                    }
                }

                override fun onDisconnected(camera: CameraDevice) {
                    clearHud()
                    stopAll()
                    finish()
                }

                override fun onError(camera: CameraDevice, error: Int) {
                    Log.e(TAG, "Camera error: $error")
                    clearHud()
                    stopAll()
                    finish()
                }
            }, cameraHandler)
        } catch (e: Exception) {
            Log.e(TAG, "openCamera failed", e)
            clearHud()
            stopAll()
            finish()
        }
    }

    private fun startSnapshot(camera: CameraDevice, width: Int, height: Int, outName: String) {
        val outDir = getExternalFilesDir(null) ?: filesDir
        val outFile = File(outDir, outName)
        val doneFile = File(outDir, "$outName.done")
        if (doneFile.exists()) doneFile.delete()

        val pReader = ImageReader.newInstance(640, 480, ImageFormat.YUV_420_888, 2)
        val jReader = ImageReader.newInstance(width, height, ImageFormat.JPEG, 2)
        previewReader = pReader
        jpegReader = jReader

        val warmupCount = AtomicInteger(0)
        val captured = AtomicBoolean(false)

        pReader.setOnImageAvailableListener({ reader ->
            reader.acquireLatestImage()?.close()
            if (warmupCount.incrementAndGet() >= 15 && captured.compareAndSet(false, true)) {
                val req = camera.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                    addTarget(jReader.surface)
                    set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO)
                    set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                    set(CaptureRequest.JPEG_QUALITY, 92.toByte())
                }
                captureSession?.capture(req.build(), null, cameraHandler)
            }
        }, cameraHandler)

        jReader.setOnImageAvailableListener({ reader ->
            val img = reader.acquireLatestImage() ?: return@setOnImageAvailableListener
            try {
                val buf = img.planes[0].buffer
                val bytes = ByteArray(buf.remaining())
                buf.get(bytes)
                FileOutputStream(outFile).use { it.write(bytes) }
                val msg = "OK ${img.width}x${img.height} bytes=${bytes.size} path=${outFile.absolutePath}"
                Log.i(TAG, "SNAPSHOT_DONE $msg")
                doneFile.writeText(msg)
            } finally {
                img.close()
                stopAll()
                finish()
            }
        }, cameraHandler)

        camera.createCaptureSession(
            listOf(pReader.surface, jReader.surface),
            object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(session: CameraCaptureSession) {
                    captureSession = session
                    val req = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                        addTarget(pReader.surface)
                        set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO)
                        set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                    }
                    session.setRepeatingRequest(req.build(), null, cameraHandler)
                }

                override fun onConfigureFailed(session: CameraCaptureSession) {
                    doneFile.writeText("ERR:configure_failed")
                    stopAll()
                    finish()
                }
            },
            cameraHandler
        )
    }

    private fun startStream(
        camera: CameraDevice,
        width: Int,
        height: Int,
        fps: Int,
        bitrate: Int,
        durationSec: Int,
        port: Int
    ) {
        val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, width, height).apply {
            setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
            setInteger(MediaFormat.KEY_BIT_RATE, bitrate)
            setInteger(MediaFormat.KEY_FRAME_RATE, fps)
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            setInteger(MediaFormat.KEY_LATENCY, 1)
            setInteger(MediaFormat.KEY_PRIORITY, 0)
        }
        val codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
        codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
        val surface = codec.createInputSurface()
        codec.start()
        mediaCodec = codec
        inputSurface = surface

        val server = ServerSocket().apply {
            reuseAddress = true
            bind(InetSocketAddress(port))
            soTimeout = (durationSec + 15) * 1000
        }
        streamServer = server

        Thread({
            try {
                Log.i(TAG, "STREAM_LISTENING port=$port ${width}x${height}@${fps}fps br=$bitrate")
                val sock = server.accept()
                sock.tcpNoDelay = true
                streamClient = sock
                val out = DataOutputStream(BufferedOutputStream(sock.getOutputStream(), 65536))
                val (lvl0, temp0) = batteryStats()
                Log.i(TAG, "STREAM_CLIENT_CONNECTED ${sock.remoteSocketAddress} bat=${lvl0}% temp=${temp0}C")

                val info = MediaCodec.BufferInfo()
                val startNs = SystemClock.elapsedRealtimeNanos()
                val deadlineNs = startNs + durationSec * 1_000_000_000L
                var nextSampleNs = startNs + 5_000_000_000L
                var seq = 0
                var totalBytes = 0L

                while (running.get() && SystemClock.elapsedRealtimeNanos() < deadlineNs) {
                    val idx = codec.dequeueOutputBuffer(info, 50_000)
                    if (idx >= 0) {
                        val encDoneNs = SystemClock.elapsedRealtimeNanos()
                        val buf = codec.getOutputBuffer(idx)
                        if (buf != null && info.size > 0) {
                            buf.position(info.offset)
                            buf.limit(info.offset + info.size)
                            val data = ByteArray(info.size)
                            buf.get(data)
                            out.writeInt(0x4D4A4652)
                            out.writeInt(seq++)
                            out.writeLong(info.presentationTimeUs)
                            out.writeLong(encDoneNs)
                            out.writeInt(info.flags)
                            out.writeInt(data.size)
                            out.write(data)
                            out.flush()
                            totalBytes += data.size
                        }
                        codec.releaseOutputBuffer(idx, false)
                        if (encDoneNs >= nextSampleNs) {
                            val (lvl, temp) = batteryStats()
                            val el = (encDoneNs - startNs) / 1e9
                            Log.i(TAG, "THERMAL_SAMPLE t=${"%.1f".format(el)}s frames=$seq bat=${lvl}% temp=${temp}C")
                            nextSampleNs = encDoneNs + 5_000_000_000L
                        }
                    }
                }
                val elapsedSec = (SystemClock.elapsedRealtimeNanos() - startNs) / 1e9
                val avgFps = if (elapsedSec > 0) seq / elapsedSec else 0.0
                val kbps = if (elapsedSec > 0) (totalBytes * 8.0 / 1000.0) / elapsedSec else 0.0
                val (lvl1, temp1) = batteryStats()
                Log.i(
                    TAG,
                    "STREAM_SUMMARY frames=$seq elapsed=${"%.2f".format(elapsedSec)}s " +
                        "fps=${"%.2f".format(avgFps)} kbps=${"%.0f".format(kbps)} " +
                        "bat=${lvl0}%->${lvl1}% temp=${temp0}C->${temp1}C"
                )
            } catch (e: Exception) {
                Log.i(TAG, "STREAM_END: ${e.javaClass.simpleName}: ${e.message}")
            } finally {
                // Auto-clear HUD on stream disconnect / end (Task 45 safety requirement)
                clearHud()
                stopAll()
                runOnUiThread { finish() }
            }
        }, "StreamSender").start()

        camera.createCaptureSession(
            listOf(surface),
            object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(session: CameraCaptureSession) {
                    captureSession = session
                    val req = camera.createCaptureRequest(CameraDevice.TEMPLATE_RECORD).apply {
                        addTarget(surface)
                        set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO)
                        set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                        set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, Range(fps, fps))
                    }
                    session.setRepeatingRequest(req.build(), null, cameraHandler)
                    Log.i(TAG, "STREAM_CAMERA_STARTED ${width}x${height}@${fps}fps")
                }

                override fun onConfigureFailed(session: CameraCaptureSession) {
                    Log.e(TAG, "Stream session configure failed")
                    clearHud()
                    stopAll()
                    finish()
                }
            },
            cameraHandler
        )
    }

    private fun stopAll() {
        if (!running.compareAndSet(true, false)) return
        clearHud()
        try { captureSession?.close() } catch (_: Throwable) {}
        captureSession = null
        try { cameraDevice?.close() } catch (_: Throwable) {}
        cameraDevice = null
        try { previewReader?.close() } catch (_: Throwable) {}
        previewReader = null
        try { jpegReader?.close() } catch (_: Throwable) {}
        jpegReader = null
        try { mediaCodec?.stop() } catch (_: Throwable) {}
        try { mediaCodec?.release() } catch (_: Throwable) {}
        mediaCodec = null
        try { inputSurface?.release() } catch (_: Throwable) {}
        inputSurface = null
        try { streamClient?.close() } catch (_: Throwable) {}
        streamClient = null
        try { streamServer?.close() } catch (_: Throwable) {}
        streamServer = null
        try { hudServer?.close() } catch (_: Throwable) {}
        hudServer = null
        try { cameraThread?.quitSafely() } catch (_: Throwable) {}
        cameraThread = null
        cameraHandler = null
    }
}
