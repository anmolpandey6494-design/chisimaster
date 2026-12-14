package com.example.chesslens

import android.graphics.Bitmap
import android.graphics.PointF
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

data class DetectedBoard(
    val warpedBoard: Bitmap,
    val cornersInFrame: List<PointF>,
    val frameWidth: Int,
    val frameHeight: Int
)

class BoardDetector {

    private var openCvReady = false

    init {
        openCvReady = runCatching { OpenCVLoader.initLocal() }.getOrDefault(false)
    }

    fun isReady(): Boolean = openCvReady

    fun detectBoard(uprightFrame: Bitmap): DetectedBoard? {
        if (!openCvReady) return null

        val rgba = Mat()
        Utils.bitmapToMat(uprightFrame, rgba)
        val gray = Mat()
        Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY)

        val frameW = uprightFrame.width
        val frameH = uprightFrame.height

        val scale = if (max(frameW, frameH) > 640) 640.0 / max(frameW, frameH) else 1.0
        val smallGray = Mat()
        if (scale < 1.0) {
            Imgproc.resize(gray, smallGray, Size(frameW * scale, frameH * scale), 0.0, 0.0, Imgproc.INTER_AREA)
        } else {
            gray.copyTo(smallGray)
        }

        val blurred = Mat()
        Imgproc.GaussianBlur(smallGray, blurred, Size(3.0, 3.0), 0.0)

        val candidates = mutableListOf<Array<Point>>()
        val smallArea = (smallGray.width() * smallGray.height()).toDouble()
        val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 3.0))

        // Pass 1: Adaptive threshold
        val thresh = Mat()
        Imgproc.adaptiveThreshold(
            blurred, thresh, 255.0,
            Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C,
            Imgproc.THRESH_BINARY_INV, 15, 4.0
        )
        Imgproc.morphologyEx(thresh, thresh, Imgproc.MORPH_CLOSE, kernel)
        collectQuadCandidates(thresh, smallArea, candidates)

        // Pass 2: Canny edges
        val edges = Mat()
        Imgproc.Canny(blurred, edges, 35.0, 110.0)
        Imgproc.dilate(edges, edges, kernel)
        collectQuadCandidates(edges, smallArea, candidates)

        var bestCornersSmall: Array<Point>? = null
        var bestScore = 0.0

        for (quad in candidates) {
            val score = scoreChessboardGrid(smallGray, quad)
            if (score > bestScore) {
                bestScore = score
                bestCornersSmall = quad
            }
        }

        val result = if (bestCornersSmall != null && bestScore >= 1.25) {
            val fullCorners = bestCornersSmall.map { Point(it.x / scale, it.y / scale) }
            val warpedRgb = warpAndSharpenBoard(rgba, fullCorners, 512)
            val outBmp = Bitmap.createBitmap(512, 512, Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(warpedRgb, outBmp)
            warpedRgb.release()

            DetectedBoard(
                warpedBoard = outBmp,
                cornersInFrame = fullCorners.map { PointF(it.x.toFloat(), it.y.toFloat()) },
                frameWidth = frameW,
                frameHeight = frameH
            )
        } else {
            null
        }

        rgba.release()
        gray.release()
        smallGray.release()
        blurred.release()
        thresh.release()
        edges.release()
        kernel.release()

        return result
    }

    private fun collectQuadCandidates(
        binaryMat: Mat,
        smallArea: Double,
        outQuads: MutableList<Array<Point>>
    ) {
        val contours = mutableListOf<MatOfPoint>()
        val hierarchy = Mat()
        Imgproc.findContours(binaryMat, contours, hierarchy, Imgproc.RETR_LIST, Imgproc.CHAIN_APPROX_SIMPLE)
        hierarchy.release()

        for (c in contours) {
            val area = Imgproc.contourArea(c)
            if (area < smallArea * 0.06 || area > smallArea * 0.94) {
                c.release()
                continue
            }

            val c2f = MatOfPoint2f(*c.toArray())
            val peri = Imgproc.arcLength(c2f, true)
            val approx = MatOfPoint2f()
            Imgproc.approxPolyDP(c2f, approx, 0.025 * peri, true)

            if (approx.rows() == 4) {
                val pts = approx.toArray()
                val mop = MatOfPoint(*pts)
                val isConvex = Imgproc.isContourConvex(mop)
                mop.release()

                if (isConvex) {
                    val ordered = orderCorners(pts)
                    val topW = hypot(ordered[1].x - ordered[0].x, ordered[1].y - ordered[0].y)
                    val botW = hypot(ordered[2].x - ordered[3].x, ordered[2].y - ordered[3].y)
                    val leftH = hypot(ordered[3].x - ordered[0].x, ordered[3].y - ordered[0].y)
                    val rightH = hypot(ordered[2].x - ordered[1].x, ordered[2].y - ordered[1].y)

                    val avgW = (topW + botW) / 2.0
                    val avgH = (leftH + rightH) / 2.0
                    val aspect = avgW / max(avgH, 1.0)
                    val sideBalanceW = min(topW, botW) / max(topW, botW)
                    val sideBalanceH = min(leftH, rightH) / max(leftH, rightH)

                    if (aspect in 0.62..1.60 && sideBalanceW > 0.62 && sideBalanceH > 0.62) {
                        outQuads.add(ordered)
                    }
                }
            }
            c2f.release()
            approx.release()
            c.release()
        }
    }

    private fun scoreChessboardGrid(gray: Mat, corners: Array<Point>): Double {
        val sz = 160
        val src = MatOfPoint2f(*corners)
        val dst = MatOfPoint2f(
            Point(0.0, 0.0),
            Point((sz - 1).toDouble(), 0.0),
            Point((sz - 1).toDouble(), (sz - 1).toDouble()),
            Point(0.0, (sz - 1).toDouble())
        )
        val m = Imgproc.getPerspectiveTransform(src, dst)
        val warped = Mat()
        Imgproc.warpPerspective(gray, warped, m, Size(sz.toDouble(), sz.toDouble()))
        src.release()
        dst.release()
        m.release()

        val gradX = Mat()
        val gradY = Mat()
        Imgproc.Sobel(warped, gradX, CvType.CV_32F, 1, 0, 3)
        Imgproc.Sobel(warped, gradY, CvType.CV_32F, 0, 1, 3)
        Core.absdiff(gradX, Scalar(0.0), gradX)
        Core.absdiff(gradY, Scalar(0.0), gradY)

        val colProfile = Mat()
        val rowProfile = Mat()
        Core.reduce(gradX, colProfile, 0, Core.REDUCE_AVG)
        Core.reduce(gradY, rowProfile, 1, Core.REDUCE_AVG)

        val colVals = FloatArray(sz)
        val rowVals = FloatArray(sz)
        colProfile.get(0, 0, colVals)
        rowProfile.get(0, 0, rowVals)

        val scoreX = gridLinePeakRatio(colVals, sz)
        val scoreY = gridLinePeakRatio(rowVals, sz)

        warped.release()
        gradX.release()
        gradY.release()
        colProfile.release()
        rowProfile.release()

        return min(scoreX, scoreY)
    }

    private fun gridLinePeakRatio(profile: FloatArray, sz: Int): Double {
        val step = sz / 8
        var onLineSum = 0.0
        var onLineCount = 0
        var offLineSum = 0.0
        var offLineCount = 0

        for (i in 4 until sz - 4) {
            val distToGrid = min(i % step, step - (i % step))
            if (distToGrid <= 2) {
                onLineSum += profile[i]
                onLineCount++
            } else if (distToGrid in 5..9) {
                offLineSum += profile[i]
                offLineCount++
            }
        }
        val onAvg = onLineSum / max(onLineCount, 1)
        val offAvg = offLineSum / max(offLineCount, 1)
        if (onAvg < 6.0) return 0.0
        return onAvg / max(offAvg, 1.0)
    }

    private fun warpAndSharpenBoard(rgba: Mat, corners: List<Point>, outSize: Int): Mat {
        val src = MatOfPoint2f(*corners.toTypedArray())
        val dst = MatOfPoint2f(
            Point(0.0, 0.0),
            Point((outSize - 1).toDouble(), 0.0),
            Point((outSize - 1).toDouble(), (outSize - 1).toDouble()),
            Point(0.0, (outSize - 1).toDouble())
        )
        val m = Imgproc.getPerspectiveTransform(src, dst)
        val warped = Mat()
        Imgproc.warpPerspective(
            rgba, warped, m,
            Size(outSize.toDouble(), outSize.toDouble()),
            Imgproc.INTER_CUBIC
        )
        src.release()
        dst.release()
        m.release()

        val blur = Mat()
        Imgproc.GaussianBlur(warped, blur, Size(0.0, 0.0), 2.0)
        val sharpened = Mat()
        Core.addWeighted(warped, 1.55, blur, -0.55, 0.0, sharpened)
        warped.release()
        blur.release()
        return sharpened
    }

    private fun orderCorners(pts: Array<Point>): Array<Point> {
        val sortedBySum = pts.sortedBy { it.x + it.y }
        val tl = sortedBySum.first()
        val br = sortedBySum.last()
        val remaining = pts.filter { it !== tl && it !== br }
        val tr = remaining.maxByOrNull { it.x - it.y } ?: remaining.first()
        val bl = remaining.minByOrNull { it.x - it.y } ?: remaining.last()
        return arrayOf(tl, tr, br, bl)
    }
}
