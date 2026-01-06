package com.github.mklkj.homrify.ocr

import com.github.mklkj.homrify.ocr.segmentation.RotatedBoundingBox
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

fun prepareBarLineImage(image: Mat): Mat {
    // Tworzymy kernel 5x3
    val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 5.0))
    val result = Mat()
    Imgproc.dilate(image, result, kernel, Point(-1.0, -1.0), 1)
    return result
}

fun detectBarLines(barLines: List<RotatedBoundingBox>, unitSize: Double): List<RotatedBoundingBox> {
    val result = mutableListOf<RotatedBoundingBox>()
    for (barLine in barLines) {
        // Filtracja po wysokości i szerokości
        if (barLine.size.height < Constants.barLineMinHeight(unitSize)) continue
        if (barLine.size.width > Constants.barLineMaxWidth(unitSize)) continue
        result.add(barLine)
    }
    return result
}
