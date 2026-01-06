package com.github.mklkj.homrify.ocr.segmentation

import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.Scalar

abstract class AnyPolygon(
    open var polygon: MatOfPoint
) : DebugDrawable()

abstract class DebugDrawable {
    abstract fun drawOntoImage(img: Mat, color: Scalar = Scalar(0.0, 0.0, 255.0))
}
