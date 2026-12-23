package mingju

import java.io.File

fun main(args: Array<String>) {
    val model = args[0]
    val duration = args[1].toLong()
    val start = System.nanoTime()
    var n = 0
    fun timed(kind: String, work: () -> String): String {
        val before = System.nanoTime()
        val value = work()
        val micros = (System.nanoTime() - before) / 1000
        val status =
            when {
                value == "ERROR" -> "error"
                micros >= 500000 -> "timeout"
                value.contains("fallback") -> "fallback"
                else -> "ok"
            }
        val rss =
            File("/proc/self/status")
                .takeIf { it.exists() }
                ?.useLines {
                    it.firstOrNull { line -> line.startsWith("VmRSS:") }?.filter(Char::isDigit)
                }
        val category = if (kind.endsWith("-v1")) kind + "-" + value.substringBefore('|') else kind
        System.err.println(
            listOf((before - start) / 1000000, category, micros, status, rss).joinToString(",")
        )
        return value
    }
    do {
        for (policy in listOf(1, 10, 11)) {
            for (profile in listOf("mcr-v1", "cs-v1", "sc-v1")) {
                val seed = 183 + n
                var req = "$profile $seed $policy\n"
                for (i in 0..90) {
                    val tag = if (policy == 1) profile else if (policy == 11) "balance-$profile" else "attack-$profile"
                    val a = timed(tag) { Brain.practice(req, "", 500) }.split("|")
                    check(a.size >= 7)
                    if (duration == 0L) println("$seed $profile $policy $i " + a.joinToString("|"))
                    if (a[0] == "END") break
                    check(i < 90 && a[3] in a[2].split(";"))
                    req += a[3] + "\n"
                }
            }
        }
        timed("basic") {
            Brain.analyze(
                "basic-v1 1 1 1 0 discard -\nhand w1 w2 w3 w4 w5 w6 p5 p5 p7 p8 p9 b4 b5 E"
            )
        }
        for (policy in listOf(2, 4, 5)) {
            val path = if (policy == 5) model else ""
            val res = timed("B$policy") { Brain.practice("mcr-v1 ${183+n} $policy\n", path, 480) }
            check(res != "ERROR")
            if (duration == 0L && policy != 4) println("B$policy " + res.split('|')[3])
        }
        n++
    } while ((System.nanoTime() - start) / 1000000000 < duration || n < 4)
}
