package com.github.mklkj.homrify.ocr.segmentation

import com.github.mklkj.homrify.ocr.calculateEdgesOfRotatedRectangle
import com.github.mklkj.homrify.ocr.doPolygonsOverlap
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.Point
import org.opencv.core.RotatedRect
import org.opencv.core.Scalar
import org.opencv.core.Size
import kotlin.math.pow
import kotlin.math.sqrt

abstract class AngledBoundingBox(
    var box: RotatedRect,
    var contours: MatOfPoint,
    override var polygon: MatOfPoint,
    val debugId: Int = 0
) : AnyPolygon(polygon) {

    val center: Point
    val size: Size
    val angle: Double
    val topLeft: Point
    val bottomLeft: Point
    val topRight: Point
    val bottomRight: Point

    init {
        // Normalizacja kąta i zamiana width/height jeśli potrzebne
        var angleAdj = box.angle
        var sizeAdj = box.size

        when {
            angleAdj > 135 -> angleAdj -= 180

            angleAdj < -135 -> angleAdj += 180

            angleAdj > 45 -> {
                angleAdj -= 90
                sizeAdj = Size(sizeAdj.height, sizeAdj.width)
            }

            angleAdj < -45 -> {
                angleAdj += 90
                sizeAdj = Size(sizeAdj.height, sizeAdj.width)
            }
        }

        this.box = RotatedRect(box.center, sizeAdj, angleAdj)
        this.center = this.box.center
        this.size = this.box.size
        this.angle = this.box.angle

        // Obliczenie narożników obrotnego prostokąta
        val corners = calculateEdgesOfRotatedRectangle(this.box)
        this.topLeft = corners[0]
        this.bottomLeft = corners[1]
        this.topRight = corners[2]
        this.bottomRight = corners[3]
    }

    // Sprawdza kolizję z innym polygonem
    fun isOverlapping(other: AnyPolygon): Boolean {
        if (!_canShapesPossiblyTouch(other)) return false
        return doPolygonsOverlap(this.polygon, other.polygon)
    }

    fun isOverlappingWithAny(others: List<AngledBoundingBox>): Boolean {
        for (other in others) {
            if (isOverlapping(other)) return true
        }
        return false
    }

    protected fun _canShapesPossiblyTouch(other: AnyPolygon): Boolean {
        val center1 = this.box.center
        val axes1 = listOf(this.box.size.width, this.box.size.height)
        val majorAxis1 = axes1.maxOrNull() ?: 0.0

        val center2: Point
        val axes2: List<Double>
        val majorAxis2: Double

        when (other) {
            is BoundingBox -> {
                center2 = other.rotatedBox.center
                axes2 = listOf(other.rotatedBox.size.width, other.rotatedBox.size.height)
                majorAxis2 = axes2.maxOrNull() ?: 0.0
            }

            is AngledBoundingBox -> {
                center2 = other.box.center
                axes2 = listOf(other.box.size.width, other.box.size.height)
                majorAxis2 = axes2.maxOrNull() ?: 0.0
            }

            else -> throw IllegalArgumentException("Unknown type: ${other::class}")
        }

        val distance = sqrt((center1.x - center2.x).pow(2) + (center1.y - center2.y).pow(2))
        return distance <= majorAxis1 + majorAxis2
    }

    override fun equals(other: Any?): Boolean {
        return if (other is AngledBoundingBox) {
            this.box == other.box
        } else false
    }

    override fun hashCode(): Int {
        return box.hashCode()
    }

    override fun toString(): String {
        return box.toString()
    }

    abstract override fun drawOntoImage(img: Mat, color: Scalar)
}
