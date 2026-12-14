package com.example.chesslens

import android.content.Context
import android.speech.tts.TextToSpeech
import java.util.Locale

class MoveSpeaker(context: Context) : TextToSpeech.OnInitListener {

    private var tts: TextToSpeech? = TextToSpeech(context.applicationContext, this)
    private var isReady = false
    private var lastSpokenMove: String? = null
    private var lastSpokenTimeMs: Long = 0L

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            val res = tts?.setLanguage(Locale.US)
            isReady = res != TextToSpeech.LANG_MISSING_DATA && res != TextToSpeech.LANG_NOT_SUPPORTED
            tts?.setSpeechRate(1.05f)
        }
    }

    fun speakMove(uciMove: String, fen: String?, force: Boolean = false) {
        if (!isReady || uciMove.length < 4) return
        val now = System.currentTimeMillis()
        if (!force && uciMove == lastSpokenMove && (now - lastSpokenTimeMs) < 6000L) {
            return
        }
        lastSpokenMove = uciMove
        lastSpokenTimeMs = now

        val phrase = formatNaturalSpeech(uciMove, fen)
        tts?.speak(phrase, TextToSpeech.QUEUE_FLUSH, null, "chess_move_$now")
    }

    fun resetLastSpoken() {
        lastSpokenMove = null
    }

    private fun formatNaturalSpeech(uciMove: String, fen: String?): String {
        val from = uciMove.substring(0, 2)
        val to = uciMove.substring(2, 4)
        val promo = if (uciMove.length >= 5) uciMove[4] else null

        val pieceName = fen?.let { pieceNameAtSquare(it, from) }
        val fromSpoken = "${from[0].uppercaseChar()} ${from[1]}"
        val toSpoken = "${to[0].uppercaseChar()} ${to[1]}"

        if (pieceName == "King" && from == "e1" && to == "g1") return "Castle kingside"
        if (pieceName == "King" && from == "e1" && to == "c1") return "Castle queenside"
        if (pieceName == "King" && from == "e8" && to == "g8") return "Castle kingside"
        if (pieceName == "King" && from == "e8" && to == "c8") return "Castle queenside"

        val base = if (pieceName != null) {
            "$pieceName, $fromSpoken to $toSpoken"
        } else {
            "$fromSpoken to $toSpoken"
        }

        return when (promo?.lowercaseChar()) {
            'q' -> "$base, promote to Queen"
            'r' -> "$base, promote to Rook"
            'b' -> "$base, promote to Bishop"
            'n' -> "$base, promote to Knight"
            else -> base
        }
    }

    private fun pieceNameAtSquare(fen: String, square: String): String? {
        val boardPart = fen.split(" ").firstOrNull() ?: return null
        val rows = boardPart.split("/")
        if (rows.size != 8) return null
        val file = square[0] - 'a'
        val rank = square[1] - '1'
        if (file !in 0..7 || rank !in 0..7) return null

        val rowStr = rows[7 - rank]
        var col = 0
        for (ch in rowStr) {
            if (ch.isDigit()) {
                col += (ch - '0')
            } else {
                if (col == file) {
                    return when (ch.lowercaseChar()) {
                        'p' -> "Pawn"
                        'n' -> "Knight"
                        'b' -> "Bishop"
                        'r' -> "Rook"
                        'q' -> "Queen"
                        'k' -> "King"
                        else -> null
                    }
                }
                col++
            }
        }
        return null
    }

    fun shutdown() {
        tts?.stop()
        tts?.shutdown()
        tts = null
    }
}
