package com.example.chesslens

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import java.nio.ByteBuffer
import java.nio.ByteOrder

class BoardVisionPipeline(context: Context) {

    // 13 classes: Empty + 6 White pieces + 6 Black pieces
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

    /**
     * Rotates the raw camera sensor bitmap to upright portrait orientation,
     * crops the centered 8x8 alignment square, classifies all 64 tiles,
     * and returns a FEN string (or null if board is invalid).
     */
    @Synchronized
    fun bitmapToFen(rawFrame: Bitmap, rotationDegrees: Int, sideToMove: PlayerSide): String? {
        val tflite = interpreter ?: return null

        val frame = if (rotationDegrees != 0) {
            val matrix = Matrix().apply { postRotate(rotationDegrees.toFloat()) }
            Bitmap.createBitmap(rawFrame, 0, 0, rawFrame.width, rawFrame.height, matrix, true)
        } else {
            rawFrame
        }

        return try {
            val minDim = minOf(frame.width, frame.height)
            val boardSize = (minDim * 0.80f).toInt()
            val startX = (frame.width - boardSize) / 2
            val startY = (frame.height - boardSize) / 2
            val tileSize = boardSize / 8
            if (tileSize <= 0) return null

            val grid = Array(8) { CharArray(8) }
            val pixels = IntArray(inputSize * inputSize)
            val buffer = ByteBuffer.allocateDirect(4 * inputSize * inputSize * 3)
                .order(ByteOrder.nativeOrder())
            val output = Array(1) { FloatArray(labels.size) }

            for (row in 0 until 8) {
                for (col in 0 until 8) {
                    val tile = Bitmap.createBitmap(
                        frame,
                        startX + col * tileSize,
                        startY + row * tileSize,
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
                    val bestIdx = output[0].indices.maxByOrNull { output[0][it] } ?: 0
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

            // Require exactly one White King and one Black King for a valid board read
            if (fenRows.count { it == 'K' } != 1 || fenRows.count { it == 'k' } != 1) {
                return null
            }

            "$fenRows ${sideToMove.fenChar} - - 0 1"
        } finally {
            if (frame !== rawFrame) frame.recycle()
        }
    }
}
