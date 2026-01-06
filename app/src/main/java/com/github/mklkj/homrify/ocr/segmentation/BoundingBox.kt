package com.github.mklkj.homrify.ocr.segmentation

import androidx.compose.ui.util.fastForEach
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.RotatedRect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.max
import kotlin.math.min

class BoundingBox(
    val box: Rect,
    val contours: MatOfPoint,
    val debugId: Int = 0
) : AnyPolygon(MatOfPoint().apply {
    val points = ArrayList<Point>()

    val center = Point(box.x + box.width / 2.0, box.y + box.height / 2.0)
    val size = Size(box.width.toDouble(), box.height.toDouble())
    val rotatedRect = RotatedRect(center, size, 0.0)

    val polygonPoints = MatOfPoint2f().apply {
        Imgproc.boxPoints(rotatedRect, this)
    }
    polygonPoints.toList().fastForEach { points.add(it) }
    fromList(points)
}) {

    val center: Point = Point(box.x + box.width / 2.0, box.y + box.height / 2.0)
    val size: Size = Size(box.width.toDouble(), box.height.toDouble())
    val rotatedBox: RotatedRect = RotatedRect(center, size, 0.0)

    override fun drawOntoImage(img: Mat, color: Scalar) {
        Imgproc.rectangle(
            img,
            Point(box.x.toDouble(), box.y.toDouble()),
            Point((box.x + box.width).toDouble(), (box.y + box.height).toDouble()),
            color,
            2
        )
    }

    fun extract(img: Mat): Mat {
        return img.submat(box.y, box.y + box.height, box.x, box.x + box.width).clone()
    }

    fun blankEverythingOutsideOfBox(img: Mat): Mat {
        val result = Mat.zeros(img.size(), img.type())
        val roi = img.submat(box.y, box.y + box.height, box.x, box.x + box.width)
        roi.copyTo(result.submat(box.y, box.y + box.height, box.x, box.x + box.width))
        return result
    }

    fun increaseSizeInEachDimension(increase: Int, imageSize: Size): BoundingBox {
        val newX1 = max(box.x - increase, 0)
        val newY1 = max(box.y - increase, 0)
        val newX2 = min(box.x + box.width + increase, imageSize.width.toInt())
        val newY2 = min(box.y + box.height + increase, imageSize.height.toInt())
        return BoundingBox(
            Rect(newX1, newY1, newX2 - newX1, newY2 - newY1),
            contours,
            debugId
        )
    }
}
