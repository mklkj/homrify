package com.github.mklkj.homrify.ocr.segmentation

import com.github.mklkj.homrify.ocr.Constants
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.RotatedRect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.tan

class RotatedBoundingBox(
    box: RotatedRect,
    contours: MatOfPoint,
    debugId: Int = 0
) : AngledBoundingBox(
    box,
    contours,
    run {
        val points2f = MatOfPoint2f()
        Imgproc.boxPoints(box, points2f)
        val points = points2f.toArray().map { Point(it.x, it.y) }.toTypedArray()
        MatOfPoint(*points)
    },
    debugId,
) {

    override fun drawOntoImage(img: Mat, color: Scalar) {
        val points2f = MatOfPoint2f().apply {
            Imgproc.boxPoints(box, this)
        }
        val pts = MatOfPoint(*points2f.toArray())
        Imgproc.drawContours(img, listOf(pts), 0, color, 2)
    }


    fun isIntersecting(other: RotatedBoundingBox): Boolean {
        if (!_canShapesPossiblyTouch(other)) return false

        val intersectionPoints = MatOfPoint2f()
        val intersectionType =
            Imgproc.rotatedRectangleIntersection(this.box, other.box, intersectionPoints)

        return intersectionType != Imgproc.INTERSECT_NONE
    }


    fun ensureMinDimension(minWidth: Double, minHeight: Double): RotatedBoundingBox {
        val newSize = Size(
            max(this.box.size.width, minWidth),
            max(this.box.size.height, minHeight)
        )
        val newBox = RotatedRect(this.box.center, newSize, this.box.angle)
        return RotatedBoundingBox(newBox, this.contours, this.debugId)
    }

    fun makeBoxThicker(thickness: Double): RotatedBoundingBox {
        if (thickness <= 0) return this
        val newSize = Size(this.box.size.width + thickness, this.box.size.height + thickness)
        val newBox = RotatedRect(this.box.center, newSize, this.box.angle)
        return RotatedBoundingBox(newBox, this.contours, this.debugId)
    }

    fun moveToXHorizontalBy(xDelta: Double): RotatedBoundingBox {
        val newCenter = Point(this.center.x + xDelta, this.center.y)
        val newBox = RotatedRect(newCenter, this.box.size, this.box.angle)
        return RotatedBoundingBox(newBox, this.contours, this.debugId)
    }

    fun makeBoxTaller(thickness: Double): RotatedBoundingBox {
        val newSize = Size(this.box.size.width, this.box.size.height + thickness)
        val newBox = RotatedRect(this.box.center, newSize, this.box.angle)
        return RotatedBoundingBox(newBox, this.contours, this.debugId)
    }

    fun makeBoxTallerKeepCenter(thickness: Double): RotatedBoundingBox {
        val newCenter = Point(this.center.x, this.center.y - thickness / 2)
        val newSize = Size(this.box.size.width, this.box.size.height + thickness)
        val newBox = RotatedRect(newCenter, newSize, this.box.angle)
        return RotatedBoundingBox(newBox, this.contours, this.debugId)
    }

    fun getCenterExtrapolated(x: Double): Double {
        val angleRad = Math.toRadians(this.box.angle)
        return (x - this.box.center.x) * tan(angleRad) + this.box.center.y
    }

    fun isOverlappingExtrapolated(other: RotatedBoundingBox, unitSize: Double): Boolean {
        val (left, right) = if (this.box.center.x > other.box.center.x) other to this else this to other

        val centerX = (left.center.x + right.center.x) / 2.0
        val tolerance = Constants.toleranceForStaffLineDetection(unitSize)
        val maxGap = Constants.maxLineGapSize(unitSize)

        if (centerX - left.center.x - left.size.width / 2 > maxGap ||
            right.center.x - centerX - right.size.width / 2 > maxGap
        ) return false

        val leftY =
            (centerX - left.box.center.x) * tan(Math.toRadians(left.box.angle)) + left.box.center.y
        val rightY =
            (centerX - right.box.center.x) * tan(Math.toRadians(right.box.angle)) + right.box.center.y

        return abs(leftY - rightY) <= tolerance
    }

    fun toBoundingBox(): BoundingBox {
        val x1 = topLeft.x.toInt()
        val y1 = topLeft.y.toInt()
        val x2 = bottomRight.x.toInt()
        val y2 = bottomRight.y.toInt()

        // Tworzymy prostokąt osiowy Rect
        val rect = Rect(x1, y1, x2 - x1, y2 - y1)

        return BoundingBox(rect, this.contours, this.debugId)
    }
}
