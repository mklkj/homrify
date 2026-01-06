package com.github.mklkj.homrify.ocr

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * Reduce the effect of uneven lighting on the image by dividing the image by its interpolated background.
 */
fun colorAdjust(image: Mat, blockSize: Int): Pair<Mat, Mat> {
    return try {
        val gray = Mat()
        Imgproc.cvtColor(image, gray, Imgproc.COLOR_BGR2GRAY)

        val (normalized, background) = removeBackgroundFromChannel(gray, blockSize)
        val claheApplied = applyClahe(normalized)

        Pair(claheApplied, background)
    } catch (e: Exception) {
        e.printStackTrace()
        Pair(image, image)
    }
}

fun applyClahe(channel: Mat): Mat {
    val clahe = Imgproc.createCLAHE(1.0, Size(8.0, 8.0))
    val result = Mat()
    clahe.apply(channel, result)
    return result
}

/**
 * Divides the image into blocks of size block_size and calculates
 * the dominant color of each block. The dominant color is then
 * used to create a background image, which is then used to divide the
 * original image. The result is an image with a more uniform background.
 */
fun removeBackgroundFromChannel(channel: Mat, blockSize: Int): Pair<Mat, Mat> {
    require(channel.type() == CvType.CV_8UC1) { "Channel must be CV_8UC1" }

    val rows = channel.rows()
    val cols = channel.cols()

    val blocksX = Math.ceil(rows.toDouble() / blockSize).toInt()
    val blocksY = Math.ceil(cols.toDouble() / blockSize).toInt()

    val backgroundPixels = Mat(blocksX, blocksY, CvType.CV_8UC1)

    val colorMin = 150
    val colorMax = 254

    val globalBackground = getDominantColor(channel, colorMin, colorMax, null)

    for (i in 0 until blocksX) {
        for (j in 0 until blocksY) {
            val rowStart = i * blockSize
            val colStart = j * blockSize
            val rowEnd = minOf(rowStart + blockSize, rows)
            val colEnd = minOf(colStart + blockSize, cols)

            val block = channel.submat(rowStart, rowEnd, colStart, colEnd)
            val value = getDominantColor(block, colorMin, colorMax, globalBackground)
            backgroundPixels.put(i, j, value.toDouble())
            block.release()
        }
    }

    val backgroundBlurred = Mat()
    Imgproc.blur(backgroundPixels, backgroundBlurred, Size(3.0, 3.0))

    val colorWhite = 255.0
    var maxBackground = 0.0

    for (i in 0 until backgroundBlurred.rows()) {
        for (j in 0 until backgroundBlurred.cols()) {
            val v = backgroundBlurred.get(i, j)[0]
            if (v < colorWhite && v > maxBackground) {
                maxBackground = v
            }
        }
    }

    for (i in 0 until backgroundBlurred.rows()) {
        for (j in 0 until backgroundBlurred.cols()) {
            val v = backgroundBlurred.get(i, j)[0]
            if (v < colorWhite) {
                backgroundBlurred.put(i, j, v + (colorWhite - maxBackground))
            }
        }
    }

    val resultBackground = Mat()
    Imgproc.resize(
        backgroundBlurred,
        resultBackground,
        Size(cols.toDouble(), rows.toDouble()),
        0.0,
        0.0,
        Imgproc.INTER_LINEAR
    )

    val division = Mat()
    Core.divide(channel, resultBackground, division, colorWhite)

    return Pair(division, resultBackground)
}

fun getDominantColor(
    gray: Mat,
    minVal: Int,
    maxVal: Int,
    default: Int?
): Int {
    require(gray.type() == CvType.CV_8UC1) { "Wrong image dtype" }

    val histogram = IntArray(256)
    val data = ByteArray((gray.total()).toInt())
    gray.get(0, 0, data)

    for (b in data) {
        val v = b.toInt() and 0xFF
        if (v in minVal..maxVal) {
            histogram[v]++
        }
    }

    var sum = 0.0
    var weight = 0.0

    for (i in minVal..maxVal) {
        val count = histogram[i]
        if (count > 0) {
            sum += i * count
            weight += count
        }
    }

    if (weight == 0.0) {
        return default ?: 0
    }

    return (sum / weight).toInt()
}
