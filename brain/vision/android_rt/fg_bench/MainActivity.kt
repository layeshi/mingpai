package visionbench

import android.app.Activity
import android.content.Intent
import android.os.Bundle
import android.view.WindowManager
import android.widget.TextView
import java.io.File
import java.util.concurrent.Executors

class MainActivity : Activity() {
    companion object {
        init {
            System.loadLibrary("onnxruntime")
            System.loadLibrary("visionbench")
        }
    }

    private external fun runBenchNative(
        workDir: String,
        backend: String,
        threads: Int,
        spin: Int,
        shapeMode: String,
        planFile: String,
        modelSuffix: String,
        affinity: String,
        save: Int,
        outDir: String,
        logPath: String,
    ): Int

    private val worker = Executors.newSingleThreadExecutor()
    private lateinit var statusView: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        statusView = TextView(this).apply {
            textSize = 16f
            setPadding(32, 64, 32, 32)
            text = "VisionBench ready (foreground top-app)"
        }
        setContentView(statusView)
        handleIntent(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handleIntent(intent)
    }

    private fun handleIntent(intent: Intent?) {
        val runId = intent?.getStringExtra("run_id") ?: return
        val backend = intent.getStringExtra("backend") ?: "xnn"
        val threads = intent.getIntExtra("threads", 4)
        val spin = intent.getIntExtra("spin", 0)
        val shape = intent.getStringExtra("shape") ?: "padded"
        val plan = intent.getStringExtra("plan") ?: "order.txt"
        val suffix = intent.getStringExtra("suffix") ?: ""
        val affinity = intent.getStringExtra("affinity") ?: "none"
        val save = intent.getIntExtra("save", 0)
        val baseDir = getExternalFilesDir(null) ?: filesDir
        val workDir = File(baseDir, intent.getStringExtra("work_subdir") ?: "bench")
        val outDir = File(baseDir, "out_$runId").apply { mkdirs() }
        val logFile = File(baseDir, "$runId.log")
        val doneFile = File(baseDir, "$runId.done")
        doneFile.delete()

        runOnUiThread {
            statusView.text = "Running $runId ($backend t=$threads spin=$spin $shape $suffix)..."
        }
        worker.submit {
            val rc = runBenchNative(
                workDir.absolutePath,
                backend,
                threads,
                spin,
                shape,
                plan,
                suffix,
                affinity,
                save,
                outDir.absolutePath,
                logFile.absolutePath,
            )
            doneFile.writeText("rc=$rc\n")
            runOnUiThread {
                statusView.text = "Finished $runId rc=$rc\nLog: ${logFile.name}"
            }
        }
    }
}
