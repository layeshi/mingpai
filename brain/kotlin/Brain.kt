package mingju

import java.util.concurrent.Executor
import java.util.concurrent.Executors

object Brain {
    init { System.loadLibrary("mingju") }
    external fun analyze(snapshot: String): String
    external fun practice(request: String, path: String, millis: Int): String
}

// All public methods and deliveries run on the same serial UI executor.
class PracticeSession(private val ui: Executor) : AutoCloseable {
    private val worker = Executors.newSingleThreadExecutor()
    private var version = 0L
    private var pending: java.util.concurrent.Future<*>? = null
    private var closed = false

    fun submit(snapshot: String, deliver: (String) -> Unit) {
        check(!closed)
        cancel()
        val expected = version
        pending = worker.submit {
            val result = Brain.analyze(snapshot)
            ui.execute {
                if (!closed && version == expected) deliver(result)
            }
        }
    }

    fun cancel() {
        version++
        pending?.cancel(false)
        pending = null
    }

    override fun close() {
        closed = true
        cancel()
        worker.shutdownNow()
    }
}
