package mingju

import java.io.File
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit

fun main(args: Array<String>) {
    val binary = args[0]
    val example = File(args[1]).readText()
    val inputs = listOf(example, File(args[2]).readText(),
        example.replace("basic-v1", "basic-v2"), example.replace("w1", "w0"),
        example + "\n21 0 out E", example.replace("b5", "?"), example)
    for (text in inputs) {
        val p = ProcessBuilder(binary).start()
        p.outputStream.bufferedWriter().use { it.write(text) }
        val expected = p.inputStream.bufferedReader().use { it.readText() }.trim()
        check(p.waitFor() in 0..1)
        check(Brain.analyze(text).trim() == expected)
    }
    val queue = LinkedBlockingQueue<Runnable>()
    fun deliver() = checkNotNull(queue.poll(5, TimeUnit.SECONDS)).run()
    val results = mutableListOf<String>()
    val session = PracticeSession { queue.add(it) }
    try {
        session.submit(example) { error("stale answer") }
        val stale = checkNotNull(queue.poll(5, TimeUnit.SECONDS))
        session.submit(inputs[1]) { results += it }
        stale.run()
        deliver()
        check(results == listOf("unsupported sc-v1"))
        session.submit(example) { error("closed session") }
        val late = checkNotNull(queue.poll(5, TimeUnit.SECONDS))
        session.close()
        late.run()
    } finally {
        session.close()
    }
    println("JNI parity on ${inputs.size} calls and stale delivery tests passed")
}
