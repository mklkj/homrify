package com.github.mklkj.homrify.ocr

import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

fun makeLinesStronger(img: Mat, kernelSize: Size): Mat {
    val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, kernelSize)

    val dilated = Mat()
    val imgUint8 = Mat()
    img.convertTo(imgUint8, CvType.CV_8UC1, 255.0)
    Imgproc.dilate(imgUint8, dilated, kernel)

    val result = Mat()
    Imgproc.threshold(dilated, result, 25.0, 1.0, Imgproc.THRESH_BINARY)

    result.convertTo(result, CvType.CV_8UC1)

    imgUint8.release()
    dilated.release()
    kernel.release()

    return result
}
