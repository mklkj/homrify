package com.github.mklkj.homrify.ocr

import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.roundToInt

fun calcTargetImageSize(width: Int, height: Int): Pair<Int, Int> {
    val targetWidth = 1920

    if (width == targetWidth) {
        return Pair(width, height)
    }

    val ratio = targetWidth.toDouble() / width.toDouble()
    val targetHeight = (height * ratio).roundToInt()

    return Pair(targetWidth, targetHeight)
}

fun resizeImage(image: Mat): Mat {
    val (targetWidth, targetHeight) = calcTargetImageSize(image.cols(), image.rows())

    // jeśli rozmiar jest już docelowy, zwróć oryginał
    if (image.cols() == targetWidth && image.rows() == targetHeight) {
        return image
    }

    val resized = Mat()
    Imgproc.resize(
        image,
        resized,
        Size(targetWidth.toDouble(), targetHeight.toDouble()),
        0.0,
        0.0,
        Imgproc.INTER_LINEAR
    )
    return resized
}
