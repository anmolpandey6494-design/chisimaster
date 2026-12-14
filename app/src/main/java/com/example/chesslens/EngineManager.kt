package com.example.chesslens

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.BufferedReader
import java.io.BufferedWriter
import java.io.File
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import kotlin.random.Random

enum class PlayMode(val label: String) {
    BASIC("Basic (<1000)"),
    HUMANIZED("Humanized"),
    PEAK("Top Notch")
}

enum class PlayerSide(val fenChar: Char, val label: String) {
    WHITE('w', "White"),
    BLACK('b', "Black")
}

class EngineManager(private val context: Context) {

    private var process: Process? = null
    private var writer: BufferedWriter? = null
    private var reader: BufferedReader? = null
    private val mutex = Mutex()

    fun isEngineAvailable(): Boolean {
        val binaryFile = File(context.applicationInfo.nativeLibraryDir, "libstockfish.so")
        return binaryFile.exists()
    }

    private fun startLocked() {
        val binaryFile = File(context.applicationInfo.nativeLibraryDir, "libstockfish.so")
        if (!binaryFile.exists()) {
            throw IllegalStateException("Stockfish binary missing at ${binaryFile.absolutePath}")
        }
        process = ProcessBuilder(binaryFile.absolutePath).redirectErrorStream(true).start()
        writer = BufferedWriter(OutputStreamWriter(process!!.outputStream))
        reader = BufferedReader(InputStreamReader(process!!.inputStream))
        sendCommand("uci")
        waitFor("uciok")
        sendCommand("isready")
        waitFor("readyok")
    }

    suspend fun getBestMove(fen: String, mode: PlayMode): String? = withContext(Dispatchers.IO) {
        if (!isValidBasicFen(fen)) return@withContext null
        mutex.withLock {
            if (process == null || process?.isAlive == false) {
                runCatching { startLocked() }.onFailure { return@withLock null }
            }
            try {
                when (mode) {
                    PlayMode.BASIC -> {
                        sendCommand("setoption name Skill Level value 1")
                        sendCommand("setoption name MultiPV value 1")
                        sendCommand("position fen $fen")
                        sendCommand("go depth 3")
                        readBestMove()
                    }
                    PlayMode.HUMANIZED -> {
                        sendCommand("setoption name Skill Level value 10")
                        sendCommand("setoption name MultiPV value 3")
                        sendCommand("position fen $fen")
                        sendCommand("go depth 10")
                        readHumanizedMove()
                    }
                    PlayMode.PEAK -> {
                        sendCommand("setoption name Skill Level value 20")
                        sendCommand("setoption name MultiPV value 1")
                        sendCommand("position fen $fen")
                        sendCommand("go movetime 1200")
                        readBestMove()
                    }
                }
            } catch (e: Exception) {
                stopLocked()
                null
            }
        }
    }

    private fun isValidBasicFen(fen: String): Boolean {
        val boardPart = fen.split(" ").firstOrNull() ?: return false
        return boardPart.count { it == 'K' } == 1 &&
            boardPart.count { it == 'k' } == 1 &&
            boardPart.count { it == '/' } == 7
    }

    private fun sendCommand(cmd: String) {
        writer?.apply {
            write("$cmd\n")
            flush()
        }
    }

    private fun waitFor(token: String) {
        while (true) {
            val line = reader?.readLine() ?: break
            if (line.contains(token)) break
        }
    }

    private fun readBestMove(): String? {
        while (true) {
            val line = reader?.readLine() ?: return null
            if (line.startsWith("bestmove")) {
                val move = line.split(" ").getOrNull(1)
                return if (move == "(none)") null else move
            }
        }
    }

    private fun readHumanizedMove(): String? {
        val pvMoves = mutableMapOf<Int, String>()
        while (true) {
            val line = reader?.readLine() ?: return null
            if (line.startsWith("info") && line.contains("multipv") && line.contains(" pv ")) {
                val tokens = line.split(" ")
                val mpvIdx = tokens.indexOf("multipv")
                val pvIdx = tokens.indexOf("pv")
                if (mpvIdx != -1 && pvIdx != -1 && pvIdx + 1 < tokens.size) {
                    val rank = tokens[mpvIdx + 1].toIntOrNull()
                    val move = tokens[pvIdx + 1]
                    if (rank != null) pvMoves[rank] = move
                }
            }
            if (line.startsWith("bestmove")) {
                val fallback = line.split(" ").getOrNull(1)?.takeIf { it != "(none)" }
                if (pvMoves.isEmpty()) return fallback
                val roll = Random.nextInt(100)
                return when {
                    roll < 65 -> pvMoves[1] ?: fallback
                    roll < 90 -> pvMoves[2] ?: pvMoves[1] ?: fallback
                    else -> pvMoves[3] ?: pvMoves[1] ?: fallback
                }
            }
        }
    }

    private fun stopLocked() {
        runCatching { sendCommand("quit") }
        process?.destroy()
        process = null
    }

    fun stop() {
        stopLocked()
    }
}
