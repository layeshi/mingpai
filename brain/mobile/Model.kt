package mingju

import android.content.Context
import android.net.Uri
import java.io.File
import java.security.MessageDigest

// Only the verified, locally converted MCR s2 snapshot is accepted.
class Model(private val context: Context) {
    private val file = File(context.noBackupFilesDir, "s2-16.bin")
    val path
        get() = if (file.isFile) file.absolutePath else ""

    fun install(uri: Uri) {
        val stage = File.createTempFile("model", ".part", context.noBackupFilesDir)
        try {
            val digest = MessageDigest.getInstance("SHA-256")
            var total = 0
            requireNotNull(context.contentResolver.openInputStream(uri)).use { input ->
                stage.outputStream().use { output ->
                    val block = ByteArray(65536)
                    while (true) {
                        val n = input.read(block)
                        if (n < 0) break
                        total += n
                        require(total in 1..28684213)
                        digest.update(block, 0, n)
                        output.write(block, 0, n)
                    }
                }
            }
            require(
                total == 28684213 &&
                    digest.digest().joinToString("") { "%02x".format(it) } ==
                        "ff4a9f7b63849e718c46274953976b32a62ed93c8f9ee02f6a7ea6c4b7f4c0f2"
            )
            check(stage.renameTo(file))
        } finally {
            stage.delete()
        }
    }

    fun remove() = file.delete()
}
