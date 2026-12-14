package com.example.chesslens

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.os.Bundle
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.sin

data class CapturedFrame(val bitmap: Bitmap, val rotationDegrees: Int)

class MainActivity : ComponentActivity() {

    private lateinit var engineManager: EngineManager
    private lateinit var visionPipeline: BoardVisionPipeline

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // Keep phone screen awake while mounted facing the computer monitor
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        engineManager = EngineManager(this)
        visionPipeline = BoardVisionPipeline(this)

        val requestPermission = registerForActivityResult(
            ActivityResultContracts.RequestPermission()
        ) { }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            != PackageManager.PERMISSION_GRANTED
        ) {
            requestPermission.launch(Manifest.permission.CAMERA)
        }

        setContent {
            MaterialTheme(colorScheme = darkColorScheme()) {
                ChessLensScreen(engineManager, visionPipeline)
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        engineManager.stop()
    }
}

@Composable
fun ChessLensScreen(
    engineManager: EngineManager,
    visionPipeline: BoardVisionPipeline
) {
    val lifecycleOwner = LocalLifecycleOwner.current
    val scope = rememberCoroutineScope()

    var selectedSide by remember { mutableStateOf(PlayerSide.WHITE) }
    var selectedMode by remember { mutableStateOf(PlayMode.HUMANIZED) }
    var liveScanEnabled by remember { mutableStateOf(true) }
    var suggestedMove by remember { mutableStateOf<String?>(null) }
    var statusText by remember { mutableStateOf("Live Scan ON — align monitor board") }
    var isScanning by remember { mutableStateOf(false) }

    val frameRef = remember { AtomicReference<CapturedFrame?>(null) }

    // Continuous Hands-Free Live Scanning Loop (stabilized over 2 consecutive identical FEN reads)
    LaunchedEffect(liveScanEnabled, selectedSide, selectedMode) {
        if (!liveScanEnabled) {
            statusText = "Live Scan paused — tap Analyze Board"
            return@LaunchedEffect
        }
        if (!visionPipeline.isModelLoaded()) {
            statusText = "Vision model missing — tap Test to check engine"
            return@LaunchedEffect
        }

        var lastCandidateFen: String? = null
        var lastAnalyzedFen: String? = null
        statusText = "Live Scan ON — watching board..."

        while (isActive && liveScanEnabled) {
            delay(1100)
            val captured = frameRef.get() ?: continue
            val fen = withContext(Dispatchers.Default) {
                visionPipeline.bitmapToFen(captured.bitmap, captured.rotationDegrees, selectedSide)
            }

            if (fen == null) {
                lastCandidateFen = null
                statusText = "Align full 8x8 board inside green frame"
                continue
            }

            // Require 2 identical reads in a row to ignore animations/glare flicker
            if (fen == lastCandidateFen && fen != lastAnalyzedFen) {
                isScanning = true
                statusText = "Board changed — calculating (${selectedMode.label})..."
                val move = engineManager.getBestMove(fen, selectedMode)
                if (move != null) {
                    suggestedMove = move
                    lastAnalyzedFen = fen
                    statusText = "Live (${selectedMode.label}) — ready"
                } else {
                    statusText = "Position unreadable — adjust camera angle"
                }
                isScanning = false
            } else {
                lastCandidateFen = fen
            }
        }
    }

    Box(modifier = Modifier.fillMaxSize()) {
        // 1. Live CameraX Preview + Frame Analyzer
        AndroidView(
            modifier = Modifier.fillMaxSize(),
            factory = { ctx ->
                val previewView = PreviewView(ctx)
                val cameraProviderFuture = ProcessCameraProvider.getInstance(ctx)
                val executor = Executors.newSingleThreadExecutor()

                cameraProviderFuture.addListener({
                    val cameraProvider = cameraProviderFuture.get()
                    val preview = Preview.Builder().build().also {
                        it.surfaceProvider = previewView.surfaceProvider
                    }
                    val analysis = ImageAnalysis.Builder()
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .build()

                    analysis.setAnalyzer(executor) { imageProxy ->
                        val rot = imageProxy.imageInfo.rotationDegrees
                        val bmp = imageProxy.toBitmap()
                        frameRef.set(CapturedFrame(bmp, rot))
                        imageProxy.close()
                    }

                    cameraProvider.unbindAll()
                    cameraProvider.bindToLifecycle(
                        lifecycleOwner,
                        CameraSelector.DEFAULT_BACK_CAMERA,
                        preview,
                        analysis
                    )
                }, ContextCompat.getMainExecutor(ctx))

                previewView
            }
        )

        // 2. 8x8 Alignment Grid + AR Directional Move Arrow
        Canvas(modifier = Modifier.fillMaxSize()) {
            val boardSize = minOf(size.width, size.height) * 0.80f
            val left = (size.width - boardSize) / 2f
            val top = (size.height - boardSize) / 2f
            val sqSize = boardSize / 8f

            drawRect(
                color = if (liveScanEnabled) Color(0xFF00E676) else Color(0xFF80CBC4),
                topLeft = Offset(left, top),
                size = Size(boardSize, boardSize),
                style = Stroke(width = 4f)
            )

            for (i in 1 until 8) {
                drawLine(
                    color = Color.White.copy(alpha = 0.35f),
                    start = Offset(left + i * sqSize, top),
                    end = Offset(left + i * sqSize, top + boardSize),
                    strokeWidth = 1.5f
                )
                drawLine(
                    color = Color.White.copy(alpha = 0.35f),
                    start = Offset(left, top + i * sqSize),
                    end = Offset(left + boardSize, top + i * sqSize),
                    strokeWidth = 1.5f
                )
            }

            suggestedMove?.takeIf { it.length >= 4 }?.let { move ->
                val start = squareToOffset(move.substring(0, 2), selectedSide, left, top, sqSize)
                val end = squareToOffset(move.substring(2, 4), selectedSide, left, top, sqSize)

                if (start != null && end != null) {
                    val arrowColor = Color(0xFFFFD600)
                    drawLine(
                        color = arrowColor,
                        start = start,
                        end = end,
                        strokeWidth = 16f,
                        cap = StrokeCap.Round
                    )

                    val angle = atan2((end.y - start.y).toDouble(), (end.x - start.x).toDouble())
                    val headLen = sqSize * 0.45f
                    val path = Path().apply {
                        moveTo(end.x, end.y)
                        lineTo(
                            end.x - headLen * cos(angle - Math.PI / 6).toFloat(),
                            end.y - headLen * sin(angle - Math.PI / 6).toFloat()
                        )
                        lineTo(
                            end.x - headLen * cos(angle + Math.PI / 6).toFloat(),
                            end.y - headLen * sin(angle + Math.PI / 6).toFloat()
                        )
                        close()
                    }
                    drawPath(path = path, color = arrowColor)
                }
            }
        }

        // 3. Top HUD Banner
        Column(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .padding(top = 40.dp)
                .background(Color.Black.copy(alpha = 0.78f), RoundedCornerShape(16.dp))
                .padding(horizontal = 24.dp, vertical = 12.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            val moveLabel = suggestedMove?.let {
                "Play: ${it.substring(0, 2).uppercase()} → ${it.substring(2, 4).uppercase()}"
            } ?: "ChessLens Live"
            Text(
                text = moveLabel,
                color = Color(0xFFFFD600),
                fontSize = 22.sp,
                fontWeight = FontWeight.Bold
            )
            Text(
                text = statusText,
                color = Color.White.copy(alpha = 0.85f),
                fontSize = 12.sp
            )
        }

        // 4. Bottom Controls
        Column(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .background(Color.Black.copy(alpha = 0.86f))
                .padding(14.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                PlayerSide.entries.forEach { side ->
                    FilterChip(
                        selected = selectedSide == side,
                        onClick = { selectedSide = side },
                        label = { Text(side.label) }
                    )
                }
                Spacer(modifier = Modifier.width(6.dp))
                Text("Live", color = Color.White, fontSize = 13.sp)
                Switch(
                    checked = liveScanEnabled,
                    onCheckedChange = { liveScanEnabled = it }
                )
            }

            Spacer(modifier = Modifier.height(6.dp))

            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                PlayMode.entries.forEach { mode ->
                    FilterChip(
                        selected = selectedMode == mode,
                        onClick = { selectedMode = mode },
                        label = { Text(mode.label, fontSize = 12.sp) }
                    )
                }
            }

            Spacer(modifier = Modifier.height(10.dp))

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Button(
                    onClick = {
                        val captured = frameRef.get() ?: return@Button
                        isScanning = true
                        statusText = "Scanning board..."
                        scope.launch {
                            val fen = withContext(Dispatchers.Default) {
                                visionPipeline.bitmapToFen(
                                    captured.bitmap,
                                    captured.rotationDegrees,
                                    selectedSide
                                )
                            }
                            if (fen == null) {
                                statusText = "Could not detect valid 8x8 board"
                            } else {
                                val move = engineManager.getBestMove(fen, selectedMode)
                                suggestedMove = move
                                statusText = if (move != null) "Mode: ${selectedMode.label}" else "Engine error"
                            }
                            isScanning = false
                        }
                    },
                    enabled = !isScanning,
                    modifier = Modifier.weight(1f)
                ) {
                    Text(if (isScanning) "Analyzing..." else "Scan Now")
                }

                OutlinedButton(
                    onClick = {
                        isScanning = true
                        statusText = "Testing Stockfish 19..."
                        scope.launch {
                            val testFen = if (selectedSide == PlayerSide.WHITE) {
                                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
                            } else {
                                "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
                            }
                            val move = engineManager.getBestMove(testFen, selectedMode)
                            suggestedMove = move
                            statusText = if (move != null) "Stockfish 19 OK (${selectedMode.label})" else "Engine binary missing"
                            isScanning = false
                        }
                    },
                    enabled = !isScanning
                ) {
                    Text("Test")
                }
            }
        }
    }
}

private fun squareToOffset(
    square: String,
    side: PlayerSide,
    left: Float,
    top: Float,
    sqSize: Float
): Offset? {
    val file = square[0] - 'a'
    val rank = square[1] - '1'
    if (file !in 0..7 || rank !in 0..7) return null

    val col = if (side == PlayerSide.WHITE) file else 7 - file
    val row = if (side == PlayerSide.WHITE) 7 - rank else rank

    return Offset(
        x = left + (col + 0.5f) * sqSize,
        y = top + (row + 0.5f) * sqSize
    )
}
