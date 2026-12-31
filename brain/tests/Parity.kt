package mingju

import java.io.File
import java.util.Base64
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit

// Same byte-for-byte inputs on JVM and Android Runtime (API 31+).
fun main(args: Array<String>) {
    val decoder = Base64.getDecoder()
    val rows = File(args.single()).readLines().map {
        it.split('\t').map { text -> String(decoder.decode(text), Charsets.UTF_8) }
    }
    require(rows.isNotEmpty())
    rows.forEachIndexed { index, (view, expected) ->
        val actual = Brain.analyze(view).trim()
        check(actual == expected) { "first mismatch #${index+1}\n$view\nexpected $expected\nactual $actual" }
        println("${index+1}\t${expected.lineSequence().first()}\tOK")
    }
    val queue = LinkedBlockingQueue<Runnable>()
    val session = PracticeSession { queue.add(it) }
    fun take() = checkNotNull(queue.poll(10, TimeUnit.SECONDS))
    val (view, answer) = rows.first()
    try {
        session.submit(view) { error("cancelled request delivered") }
        val cancelled = take()
        session.cancel()
        cancelled.run()
        session.submit(view) { error("previous game delivered") }
        val old = take()
        var delivered = 0
        session.submit(view.replaceFirst(" 1 1 1 ", " 2 1 2 ")) {
            check(it.trim() == answer)
            delivered++
        }
        old.run()
        take().run()
        check(delivered == 1)
        session.submit(view) { error("closed session delivered") }
        val stale = take()
        session.close()
        stale.run()
    } finally {
        session.close()
    }
    println("${rows.size} parity cases, cancel, new game and close passed")
    for (rule in listOf("cs-v1", "sc-v1", "mcr-v1"))
        check(Brain.practice("$rule 42 902\n", "", 500) == "ERROR")
    var steps = 0
    for (seed in 9300 until 9332) {
        val moves = mutableListOf<String>()
        while (true) {
            val result = Brain.practice("cs-v2 $seed 902\n" + moves.joinToString("\n"), "", 500)
            val fields = result.split("|")
            check(fields.size >= 7 && moves.size < 350)
            if (fields[0] == "END") {
                check(fields[6].trim().split(" ").sumOf { it.toInt() } == 0)
                println("cs-v2 $seed ${moves.joinToString(";")} $result")
                break
            }
            check(fields[3] in fields[2].split(";"))
            moves.add(fields[3])
            steps++
        }
    }
    println("CS2 32 games, $steps legal decisions, version guards passed")
}
