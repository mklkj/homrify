package com.github.mklkj.homrify.ocr

import org.opencv.core.Mat
import org.opencv.core.MatOfFloat
import org.opencv.core.MatOfInt
import org.opencv.core.MatOfPoint
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * Find the largest contour on the image, which is expected to be the paper of sheet music
 * and extracts it from the image. If no contour is found, then the image is assumed to be
 * a full page view of sheet music and is returned as is.
 */
fun autocrop(img: Mat): Mat {
    // convert to grayscale
    val gray = Mat()
    Imgproc.cvtColor(img, gray, Imgproc.COLOR_BGR2GRAY)

    // histogram z kanału 0 (B)
    val hist = Mat()
    Imgproc.calcHist(
        listOf(img),
        MatOfInt(0),
        Mat(),
        hist,
        MatOfInt(256),
        MatOfFloat(0f, 256f)
    )

    // dominant color (max histogram bin)
    var dominantColor = 0
    var maxValue = 0.0
    for (i in 0 until 256) {
        val v = hist.get(i, 0)[0]
        if (v > maxValue) {
            maxValue = v
            dominantColor = i
        }
    }

    // threshold
    val thresh = Mat()
    Imgproc.threshold(
        gray,
        thresh,
        (dominantColor - 30).coerceAtLeast(0).toDouble(),
        255.0,
        Imgproc.THRESH_BINARY
    )

    // morphology close
    val kernelClose = Imgproc.getStructuringElement(
        Imgproc.MORPH_RECT,
        Size(7.0, 7.0)
    )
    val morph = Mat()
    Imgproc.morphologyEx(thresh, morph, Imgproc.MORPH_CLOSE, kernelClose)

    // morphology erode
    val kernelErode = Imgproc.getStructuringElement(
        Imgproc.MORPH_RECT,
        Size(9.0, 9.0)
    )
    Imgproc.erode(morph, morph, kernelErode)

    // find contours
    val contours = ArrayList<MatOfPoint>()
    Imgproc.findContours(
        morph,
        contours,
        Mat(),
        Imgproc.RETR_EXTERNAL,
        Imgproc.CHAIN_APPROX_SIMPLE
    )

    // get largest contour
    var biggestContour: MatOfPoint? = null
    var maxArea = 0.0

    for (c in contours) {
        val area = Imgproc.contourArea(c)
        if (area > maxArea) {
            maxArea = area
            biggestContour = c
        }
    }

    // no contour found → return original
    if (biggestContour == null) {
        return img
    }

    // bounding box
    val rect = Imgproc.boundingRect(biggestContour)

    val pageWidth = img.cols()
    val pageHeight = img.rows()

    // same logic as Python
    val isFullPageView =
        rect.x < pageWidth * 0.25 || rect.y < pageHeight * 0.25

    if (isFullPageView) {
        return img
    }

    // crop
    return img.submat(
        rect.y,
        rect.y + rect.height,
        rect.x,
        rect.x + rect.width
    )
}
