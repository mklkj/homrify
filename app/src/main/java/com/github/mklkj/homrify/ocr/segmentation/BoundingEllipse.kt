package com.github.mklkj.homrify.ocr.segmentation

import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.Point
import org.opencv.core.RotatedRect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.cos
import kotlin.math.sin

class BoundingEllipse(
    box: RotatedRect,
    contours: MatOfPoint,
    debugId: Int = 0
) : AngledBoundingBox(
    box,
    contours,
    createEllipsePoly(box),
    debugId
) {

    companion object {
        // Tworzy punkty elipsy (odpowiednik cv2.ellipse2Poly)
        private fun createEllipsePoly(box: RotatedRect): MatOfPoint {
            val center = box.center
            val size = box.size
            val angle = box.angle.toInt()
            val points = mutableListOf<Point>()

            // OpenCV ellipse2Poly w Pythonie: (center, axes/2, angle, 0, 360, 1)
            // Tutaj generujemy 360 punktów co 1 stopień
            for (theta in 0..360 step 1) {
                val rad = Math.toRadians(theta.toDouble())
                val x =
                    center.x + (size.width / 2) * cos(rad) * cos(Math.toRadians(angle.toDouble())) -
                            (size.height / 2) * sin(rad) * sin(Math.toRadians(angle.toDouble()))
                val y =
                    center.y + (size.width / 2) * cos(rad) * sin(Math.toRadians(angle.toDouble())) +
                            (size.height / 2) * sin(rad) * cos(Math.toRadians(angle.toDouble()))
                points.add(Point(x, y))
            }

            val mat = MatOfPoint()
            mat.fromList(points)
            return mat
        }
    }

    fun drawOntoImage(img: Mat) {
        drawOntoImage(img, Scalar(0.0, 0.0, 255.0))
    }

    override fun drawOntoImage(img: Mat, color: Scalar) {
        Imgproc.ellipse(img, box, color, 2)
    }

    fun makeBoxThicker(thickness: Double): BoundingEllipse {
        val newBox = RotatedRect(
            box.center,
            Size(box.size.width + thickness, box.size.height + thickness),
            box.angle
        )
        return BoundingEllipse(newBox, contours, debugId)
    }

    fun makeBoxTaller(thickness: Double): RotatedBoundingBox {
        val newBox = RotatedRect(
            box.center,
            Size(box.size.width, box.size.height + thickness),
            box.angle
        )
        return RotatedBoundingBox(newBox, contours, debugId)
    }
}
