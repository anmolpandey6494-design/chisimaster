package com.example.chesslens

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import java.nio.ByteBuffer
import java.nio.ByteOrder

data class BoardScanResult(
    val fen: String,
    val avgConfidence: Float
)

class BoardVisionPipeline(context: Context) {

    private val labels = charArrayOf(
        '1', 'P', 'N', 'B', 'R', 'Q', 'K', 'p', 'n', 'b', 'r', 'q', 'k'
    )
    private val inputSize = 64
    private var interpreter: Interpreter? = null

    init {
        runCatching {
            val model = FileUtil.loadMappedFile(context, "piece_classifier.tflite")
            val options = Interpreter.Options().apply { setNumThreads(4) }
            interpreter = Interpreter(model, options)
        }
    }

    fun isModelLoaded(): Boolean = interpreter != null

    fun rotateToUpright(rawFrame: Bitmap, rotationDegrees: Int): Bitmap {
        if (rotationDegrees == 0) return rawFrame
        val matrix = Matrix().apply { postRotate(rotationDegrees.toFloat()) }
        return Bitmap.createBitmap(rawFrame, 0, 0, rawFrame.width, rawFrame.height, matrix, true)
    }

    @Synchronized
    fun warpedBoardToFen(warpedBoard: Bitmap, sideToMove: PlayerSide): BoardScanResult? {
        val tflite = interpreter ?: return null

        val tileSize = warpedBoard.width / 8
        if (tileSize <= 0) return null

        val grid = Array(8) { CharArray(8) }
        val pixels = IntArray(inputSize * inputSize)
        val buffer = ByteBuffer.allocateDirect(4 * inputSize * inputSize * 3)
            .order(ByteOrder.nativeOrder())
        val output = Array(1) { FloatArray(labels.size) }

        var confSum = 0f

        for (row in 0 until 8) {
            for (col in 0 until 8) {
                val tile = Bitmap.createBitmap(
                    warpedBoard,
                    col * tileSize,
                    row * tileSize,
                    tileSize,
                    tileSize
                )
                val scaled = Bitmap.createScaledBitmap(tile, inputSize, inputSize, true)
                tile.recycle()

                buffer.rewind()
                scaled.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)
                scaled.recycle()

                for (px in pixels) {
                    buffer.putFloat(((px shr 16) and 0xFF) / 255f)
                    buffer.putFloat(((px shr 8) and 0xFF) / 255f)
                    buffer.putFloat((px and 0xFF) / 255f)
                }

                tflite.run(buffer, output)
                var bestIdx = 0
                var bestProb = output[0][0]
                for (i in 1 until labels.size) {
                    if (output[0][i] > bestProb) {
                        bestProb = output[0][i]
                        bestIdx = i
                    }
                }
                confSum += bestProb

                val pieceChar = labels[bestIdx]
                val fenRow = if (sideToMove == PlayerSide.WHITE) row else 7 - row
                val fenCol = if (sideToMove == PlayerSide.WHITE) col else 7 - col
                grid[fenRow][fenCol] = pieceChar
            }
        }

        val fenRows = grid.joinToString("/") { rowChars ->
            val sb = StringBuilder()
            var emptyCount = 0
            for (ch in rowChars) {
                if (ch == '1') {
                    emptyCount++
                } else {
                    if (emptyCount > 0) {
                        sb.append(emptyCount)
                        emptyCount = 0
                    }
                    sb.append(ch)
                }
            }
            if (emptyCount > 0) sb.append(emptyCount)
            sb.toString()
        }

        val whiteKings = fenRows.count { it == 'K' }
        val blackKings = fenRows.count { it == 'k' }
        val totalPieces = fenRows.count { it.isLetter() }
        if (whiteKings != 1 || blackKings != 1 || totalPieces > 32) {
            return null
        }

        val avgConf = confSum / 64f
        if (avgConf < 0.50f) return null

        return BoardScanResult(
            fen = "$fenRows ${sideToMove.fenChar} - - 0 1",
            avgConfidence = avgConf
        )
    }
}
