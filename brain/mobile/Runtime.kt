package mingju

import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import java.util.concurrent.Executors
import java.util.concurrent.Future

enum class Tier(val label: String) {
    FULL("完整"),
    NO_CACHE("停止预计算"),
    NO_SAMPLE("停用模拟"),
    NO_SEARCH("停用搜索"),
    LIGHT("轻量策略"),
    LOW_FPS("低帧率"),
    BASIC("基础讲解");

    fun policy(rule: String, selected: Int): Int =
        when {
            this == BASIC -> 1
            this >= LIGHT && selected == 902 -> 1
            this >= LIGHT && selected in 10..11 -> if (rule == "mcr-v1") 2 else 1
            rule != "mcr-v1" -> selected
            this >= LIGHT && selected == 5 -> 2
            this >= NO_SEARCH && selected in 3..4 -> 2
            this >= NO_SAMPLE && selected == 7 -> 2
            else -> selected
        }
}

// Calls and invalidation are serialized by the Activity's main looper.
class Runtime : AutoCloseable {
    private val ui = Handler(Looper.getMainLooper())
    private val worker = Executors.newSingleThreadExecutor()
    private var generation = 0L
    private var task: Future<*>? = null
    private var cache: Pair<String, String>? = null
    var tier = Tier.FULL
        private set

    fun invalidate() {
        generation++
        task?.cancel(false)
        ui.removeCallbacksAndMessages(null)
        cache = null
    }

    fun load(level: Int, reason: String) {
        val target = Tier.values()[level.coerceIn(0, 6)]
        if (tier == target) return
        invalidate()
        while (tier != target) {
            tier = Tier.values()[tier.ordinal + if (tier < target) 1 else -1]
            Log.i("Mingju", "load=$tier reason=$reason")
        }
    }

    fun run(
        key: String,
        deep: Boolean = false,
        prepare: Boolean = false,
        work: (Int) -> String,
        deliver: (String) -> Unit,
    ) {
        if (prepare && tier != Tier.FULL) return
        val hit = cache?.takeIf { it.first == key }?.second
        invalidate()
        if (hit != null) {
            deliver(hit)
            return
        }
        val id = generation
        val start = SystemClock.elapsedRealtime()
        val limit = if (deep) 3000L else 500L
        fun finish(value: String) {
            if (id != generation) return
            generation++
            ui.removeCallbacksAndMessages(null)
            val elapsed = SystemClock.elapsedRealtime() - start
            val answer = if (elapsed >= limit) "TIMEOUT" else value
            Log.i(
                "Mingju",
                "tier=$tier ms=$elapsed status=" +
                    answer.substringBefore('|').substringBefore(' ').take(12),
            )
            if (prepare) {
                if (answer != "TIMEOUT" && answer != "ERROR") cache = key to answer
            } else deliver(answer)
        }
        ui.postDelayed({ finish("TIMEOUT") }, limit)
        task =
            worker.submit {
                val left = limit - (SystemClock.elapsedRealtime() - start)
                val answer =
                    if (left <= 0) "TIMEOUT"
                    else runCatching { work(left.toInt()) }.getOrDefault("ERROR")
                ui.post { finish(answer) }
            }
    }

    override fun close() {
        invalidate()
        worker.shutdownNow()
    }
}
