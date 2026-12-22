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
}
