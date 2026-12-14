package com.example.chesslens

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.PointF
import android.os.Bundle
import android.util.Size as AndroidSize
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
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
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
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
import kotlin.math.max
import kotlin.math.sin

data class CapturedFrame(val bitmap: Bitmap, val rotationDegrees: Int)

data class TrackedOverlay(
    val cornersInFrame: List<PointF>,
    val frameWidth: Int,
    val frameHeight: Int
)

class MainActivity : ComponentActivity() {

    private lateinit var engineManager: EngineManager
    private lateinit var visionPipeline: BoardVisionPipeline
    private lateinit var boardDetector: BoardDetector
    private lateinit var moveSpeaker: MoveSpeaker

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        boardDetector = BoardDetector()
        engineManager = EngineManager(this)
        visionPipeline = BoardVisionPipeline(this)
        moveSpeaker = MoveSpeaker(this)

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
                ChessLensScreen(engineManager, visionPipeline, boardDetector, moveSpeaker)
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        engineManager.stop()
        moveSpeaker.shutdown()
    }
}

@Composable
fun ChessLensScreen(
    engineManager: EngineManager,
    visionPipeline: BoardVisionPipeline,
    boardDetector: BoardDetector,
    moveSpeaker: MoveSpeaker
) {
    val lifecycleOwner = LocalLifecycleOwner.current
    val scope = rememberCoroutineScope()

    var selectedSide by remember { mutableStateOf(PlayerSide.WHITE) }
    var selectedMode by remember { mutableStateOf(PlayMode.HUMANIZED) }
    var voiceEnabled by remember { mutableStateOf(true) }
    var liveScanEnabled by remember { mutableStateOf(true) }

    var suggestedMove by remember { mutableStateOf<String?>(null) }
    var lastFen by remember { mutableStateOf<String?>(null) }
    var trackedOverlay by remember { mutableStateOf<TrackedOverlay?>(null) }
    var statusText by remember { mutableStateOf("Freehand Scan ON — point anywhere at a chessboard") }
    var isCalculating by remember { mutableStateOf(false) }

    val frameRef = remember { AtomicReference<CapturedFrame?>(null) }

    LaunchedEffect(liveScanEnabled, selectedSide, selectedMode) {
        if (!liveScanEnabled) {
            statusText = "Live Scan paused"
            return@LaunchedEffect
        }
        if (!boardDetector.isReady()) {
            statusText = "OpenCV failed to initialize"
            return@LaunchedEffect
        }
        if (!visionPipeline.isModelLoaded()) {
            statusText = "Vision model missing — tap Test"
            return@LaunchedEffect
        }

        var lastAnalyzedFen: String? = null
        statusText = "Scanning full camera view..."

        while (isActive && liveScanEnabled) {
            delay(380)
            val captured = frameRef.get() ?: continue

            val scanOutput = withContext(Dispatchers.Default) {
                val upright = visionPipeline.rotateToUpright(captured.bitmap, captured.rotationDegrees)
                try {
                    val detected = boardDetector.detectBoard(upright) ?: return@withContext null
                    val scan = visionPipeline.warpedBoardToFen(detected.warpedBoard, selectedSide)
                    detected.warpedBoard.recycle()
                    Pair(
                        TrackedOverlay(detected.cornersInFrame, detected.frameWidth, detected.frameHeight),
                        scan
                    )
                } finally {
                    if (upright !== captured.bitmap) upright.recycle()
                }
            }

            if (scanOutput == null) {
                trackedOverlay = null
                statusText = "Looking for a chessboard anywhere in view..."
                continue
            }

            val (overlay, scan) = scanOutput
            trackedOverlay = overlay

            if (scan == null) {
                statusText = "Board found — moving closer / focusing..."
                continue
            }

            if (scan.fen != lastAnalyzedFen) {
                isCalculating = true
                statusText = "Board locked (${(scan.avgConfidence * 100).toInt()}%) — thinking..."
                val move = engineManager.getBestMove(scan.fen, selectedMode)
                if (move != null) {
                    suggestedMove = move
                    lastFen = scan.fen
                    lastAnalyzedFen = scan.fen
                    statusText = "Locked (${selectedMode.label})"
                    if (voiceEnabled) {
                        moveSpeaker.speakMove(move, scan.fen)
                    }
                }
                isCalculating = false
            }
        }
    }

    Box(modifier = Modifier.fillMaxSize()) {
        AndroidView(
            modifier = Modifier.fillMaxSize(),
            factory = { ctx ->
                val previewView = PreviewView(ctx).apply {
                    scaleType = PreviewView.ScaleType.FILL_CENTER
                }
                val cameraProviderFuture = ProcessCameraProvider.getInstance(ctx)
                val executor = Executors.newSingleThreadExecutor()

                cameraProviderFuture.addListener({
                    val cameraProvider = cameraProviderFuture.get()
                    val preview = Preview.Builder().build().also {
                        it.surfaceProvider = previewView.surfaceProvider
                    }

                    val resSelector = ResolutionSelector.Builder()
                        .setResolutionStrategy(
                            ResolutionStrategy(
                                AndroidSize(1280, 720),
                                ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                            )
                        )
                        .build()

                    val analysis = ImageAnalysis.Builder()
                        .setResolutionSelector(resSelector)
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

        Canvas(modifier = Modifier.fillMaxSize()) {
            val overlay = trackedOverlay ?: return@Canvas
            if (overlay.cornersInFrame.size != 4) return@Canvas

            val scale = max(size.width / overlay.frameWidth, size.height / overlay.frameHeight)
            val dx = (size.width - overlay.frameWidth * scale) / 2f
            val dy = (size.height - overlay.frameHeight * scale) / 2f

            val screenCorners = overlay.cornersInFrame.map { pt ->
                Offset(pt.x * scale + dx, pt.y * scale + dy)
            }

            val borderPath = Path().apply {
                moveTo(screenCorners[0].x, screenCorners[0].y)
                lineTo(screenCorners[1].x, screenCorners[1].y)
                lineTo(screenCorners[2].x, screenCorners[2].y)
                lineTo(screenCorners[3].x, screenCorners[3].y)
                close()
            }
            drawPath(
                path = borderPath,
                color = Color(0xFF00E676),
                style = Stroke(width = 6f, join = StrokeJoin.Round)
            )

            suggestedMove?.takeIf { it.length >= 4 }?.let { move ->
                val boardToScreen = Matrix()
                val srcUnit = floatArrayOf(
                    0f, 0f,
                    8f, 0f,
                    8f, 8f,
                    0f, 8f
                )
                val dstScreen = floatArrayOf(
                    screenCorners[0].x, screenCorners[0].y,
                    screenCorners[1].x, screenCorners[1].y,
                    screenCorners[2].x, screenCorners[2].y,
                    screenCorners[3].x, screenCorners[3].y
                )
                boardToScreen.setPolyToPoly(srcUnit, 0, dstScreen, 0, 4)

                val startBoard = squareToBoardCoords(move.substring(0, 2), selectedSide)
                val endBoard = squareToBoardCoords(move.substring(2, 4), selectedSide)

                if (startBoard != null && endBoard != null) {
                    val pts = floatArrayOf(startBoard.first, startBoard.second, endBoard.first, endBoard.second)
                    boardToScreen.mapPoints(pts)

                    val start = Offset(pts[0], pts[1])
                    val end = Offset(pts[2], pts[3])
                    val arrowColor = Color(0xFFFFD600)

                    drawLine(
                        color = Color.Black.copy(alpha = 0.45f),
                        start = start,
                        end = end,
                        strokeWidth = 22f,
                        cap = StrokeCap.Round
                    )
                    drawLine(
                        color = arrowColor,
                        start = start,
                        end = end,
                        strokeWidth = 14f,
                        cap = StrokeCap.Round
                    )

                    val angle = atan2((end.y - start.y).toDouble(), (end.x - start.x).toDouble())
                    val headLen = 36f
                    val headPath = Path().apply {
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
                    drawPath(path = headPath, color = arrowColor)
                }
            }
        }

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
            } ?: "ChessLens Freehand"
            Text(
                text = moveLabel,
                color = Color(0xFFFFD600),
                fontSize = 24.sp,
                fontWeight = FontWeight.Bold
            )
            Text(
                text = statusText,
                color = Color.White.copy(alpha = 0.88f),
                fontSize = 12.sp
            )
        }

        Column(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .background(Color.Black.copy(alpha = 0.85f))
                .padding(14.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                PlayerSide.entries.forEach { side ->
                    FilterChip(
                        selected = selectedSide == side,
                        onClick = {
                            selectedSide = side
                            moveSpeaker.resetLastSpoken()
                        },
                        label = { Text(side.label, fontSize = 12.sp) }
                    )
                }
                FilterChip(
                    selected = voiceEnabled,
                    onClick = { voiceEnabled = !voiceEnabled },
                    label = { Text(if (voiceEnabled) "Voice ON" else "Voice OFF", fontSize = 12.sp) }
                )
                FilterChip(
                    selected = liveScanEnabled,
                    onClick = { liveScanEnabled = !liveScanEnabled },
                    label = { Text(if (liveScanEnabled) "Live ON" else "Paused", fontSize = 12.sp) }
                )
            }

            Spacer(modifier = Modifier.height(4.dp))

            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                PlayMode.entries.forEach { mode ->
                    FilterChip(
                        selected = selectedMode == mode,
                        onClick = {
                            selectedMode = mode
                            moveSpeaker.resetLastSpoken()
                        },
                        label = { Text(mode.label, fontSize = 12.sp) }
                    )
                }
            }

            Spacer(modifier = Modifier.height(8.dp))

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Button(
                    onClick = {
                        suggestedMove?.let { moveSpeaker.speakMove(it, lastFen, force = true) }
                    },
                    enabled = suggestedMove != null,
                    modifier = Modifier.weight(1f)
                ) {
                    Text("Repeat Move")
                }

                OutlinedButton(
                    onClick = {
                        isCalculating = true
                        statusText = "Testing Engine + Voice..."
                        scope.launch {
                            val testFen = if (selectedSide == PlayerSide.WHITE) {
                                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
                            } else {
                                "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
                            }
                            val move = engineManager.getBestMove(testFen, selectedMode)
                            suggestedMove = move
                            lastFen = testFen
                            statusText = if (move != null) "Engine & Voice OK" else "Engine missing"
                            if (move != null && voiceEnabled) {
                                moveSpeaker.speakMove(move, testFen, force = true)
                            }
                            isCalculating = false
                        }
                    },
                    enabled = !isCalculating
                ) {
                    Text("Test")
                }
            }
        }
    }
}

private fun squareToBoardCoords(square: String, side: PlayerSide): Pair<Float, Float>? {
    val file = square[0] - 'a'
    val rank = square[1] - '1'
    if (file !in 0..7 || rank !in 0..7) return null

    val col = if (side == PlayerSide.WHITE) file else 7 - file
    val row = if (side == PlayerSide.WHITE) 7 - rank else rank
    return Pair(col + 0.5f, row + 0.5f)
}
