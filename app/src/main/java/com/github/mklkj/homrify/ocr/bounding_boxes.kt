package com.github.mklkj.homrify.ocr

import com.github.mklkj.homrify.ocr.segmentation.AngledBoundingBox
import com.github.mklkj.homrify.ocr.segmentation.BoundingEllipse
import com.github.mklkj.homrify.ocr.segmentation.RotatedBoundingBox
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.RotatedRect
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

fun createBoundingEllipses(
    img: Mat,
    skipMerging: Boolean = false,
    minSize: Size? = null,
    maxSize: Size? = null
): List<BoundingEllipse> {

    val contours = ArrayList<MatOfPoint>()
    Imgproc.findContours(img, contours, Mat(), Imgproc.RETR_TREE, Imgproc.CHAIN_APPROX_SIMPLE)

    val boxes = mutableListOf<BoundingEllipse>()

    for ((i, contour) in contours.withIndex()) {
        val minLengthToFitEllipse = 5
        if (contour.rows() < minLengthToFitEllipse) continue

        // Dopasowanie elipsy
        val fitBox = Imgproc.fitEllipse(MatOfPoint2f(*contour.toArray()))

        // Sprawdzenie poprawności rozmiaru
        if (!hasBoxValidSize(fitBox)) continue

        val box = BoundingEllipse(fitBox, contour, debugId = i)

        // Min size
        if (minSize != null && (box.size.width < minSize.width || box.size.height < minSize.height)) {
            continue
        }

        // Max size
        if (maxSize != null && (box.size.width > maxSize.width || box.size.height > maxSize.height)) {
            continue
        }

        boxes.add(box)
    }

    return if (skipMerging) {
        boxes
    } else {
        getEllipseForWholeGroup(mergeOverlayingBoundingBoxes(boxes))
    }
}

fun hasBoxValidSize(box: RotatedRect): Boolean {
    val width = box.size.width
    val height = box.size.height
    return !width.isNaN() && !height.isNaN() && width > 0 && height > 0
}

fun mergeOverlayingBoundingBoxes(
    boxes: List<AngledBoundingBox>
): List<List<AngledBoundingBox>> {
    val initialGroups = boxes.map { listOf(it) }.toMutableList()
    return mergeGroupsOptimized(initialGroups)
}

fun mergeGroupsOptimized(groups: List<List<AngledBoundingBox>>): List<List<AngledBoundingBox>> {
    val n = groups.size
    val uf = UnionFind(n)

    for (i in 0 until n) {
        for (j in i + 1 until n) {
            if (doGroupsOverlap(groups[i], groups[j])) {
                uf.union(i, j)
            }
        }
    }

    val mergedGroups = mutableMapOf<Int, MutableList<AngledBoundingBox>>()
    for (i in 0 until n) {
        val root = uf.find(i)
        if (mergedGroups[root] == null) {
            mergedGroups[root] = mutableListOf()
        }
        mergedGroups[root]!!.addAll(groups[i])
    }

    return mergedGroups.values.toList()
}

fun doGroupsOverlap(group1: List<AngledBoundingBox>, group2: List<AngledBoundingBox>): Boolean {
    for (box1 in group1) {
        for (box2 in group2) {
            if (box1.isOverlapping(box2)) {
                return true
            }
        }
    }
    return false
}

fun getEllipseForWholeGroup(groups: List<List<AngledBoundingBox>>): List<BoundingEllipse> {
    val result = mutableListOf<BoundingEllipse>()
    for (group in groups) {
        val allPoints = group.flatMap { it.contours.toList() }
        val completeContour = MatOfPoint()
        completeContour.fromList(allPoints)
        val completeContour2f = MatOfPoint2f(*completeContour.toArray())
        val box = Imgproc.minAreaRect(completeContour2f)
        result.add(BoundingEllipse(box, completeContour))
    }
    return result
}

class UnionFind(n: Int) {
    private val parent: IntArray = IntArray(n) { it }
    private val rank: IntArray = IntArray(n) { 0 }

    fun find(x: Int): Int {
        if (parent[x] != x) {
            parent[x] = find(parent[x]) // path compression
        }
        return parent[x]
    }

    fun union(x: Int, y: Int) {
        val rootX = find(x)
        val rootY = find(y)

        if (rootX != rootY) {
            // Union by rank
            when {
                rank[rootX] > rank[rootY] -> parent[rootY] = rootX
                rank[rootX] < rank[rootY] -> parent[rootX] = rootY
                else -> {
                    parent[rootY] = rootX
                    rank[rootX] += 1
                }
            }
        }
    }
}

fun calculateEdgesOfRotatedRectangle(box: RotatedRect): List<Point> {
    val center = box.center
    val halfWidth = box.size.width / 2.0
    val halfHeight = box.size.height / 2.0

    val topLeft = Point(center.x - halfWidth, center.y - halfHeight)
    val bottomLeft = Point(center.x - halfWidth, center.y + halfHeight)
    val topRight = Point(center.x + halfWidth, center.y - halfHeight)
    val bottomRight = Point(center.x + halfWidth, center.y + halfHeight)

    return listOf(topLeft, bottomLeft, topRight, bottomRight)
}

fun doPolygonsOverlap(poly1: MatOfPoint, poly2: MatOfPoint): Boolean {
    val points1 = poly1.toArray()
    val points2 = poly2.toArray()

    // Sprawdzenie, czy jakikolwiek punkt poly1 znajduje się w poly2
    for (point in points1) {
        if (Imgproc.pointPolygonTest(MatOfPoint2f(*points2), point, false) >= 0) {
            return true
        }
    }

    // Sprawdzenie, czy jakikolwiek punkt poly2 znajduje się w poly1
    for (point in points2) {
        if (Imgproc.pointPolygonTest(MatOfPoint2f(*points1), point, false) >= 0) {
            return true
        }
    }

    return false
}

fun createRotatedBoundingBoxes(
    img: Mat,
    skipMerging: Boolean = false,
    minSize: Size? = null,
    maxSize: Size? = null,
    thickenBoxes: Double? = null
): List<RotatedBoundingBox> {

    // Znajdowanie konturów
    val contoursList = mutableListOf<MatOfPoint>()
    Imgproc.findContours(img.clone(), contoursList, Mat(), Imgproc.RETR_TREE, Imgproc.CHAIN_APPROX_SIMPLE)

    var boxes = mutableListOf<RotatedBoundingBox>()

    for ((i, contour) in contoursList.withIndex()) {
        val fitBox = Imgproc.minAreaRect(MatOfPoint2f(*contour.toArray()))
        if (!hasBoxValidSize(fitBox)) continue

        val box = RotatedBoundingBox(fitBox, contour, debugId = i)

        // Filtracja po minSize
        if (minSize != null) {
            if (box.size.width < minSize.width || box.size.height < minSize.height) continue
        }

        // Filtracja po maxSize
        if (maxSize != null) {
            if (maxSize.width > 0 && box.size.width > maxSize.width) continue
            if (maxSize.height > 0 && box.size.height > maxSize.height) continue
        }

        boxes.add(box)
    }

    if (skipMerging) return boxes

    // Opcjonalne pogrubienie boxów
    if (thickenBoxes != null) {
        boxes = boxes.map { it.makeBoxThicker(thickenBoxes) }.toMutableList()
    }

    // Scalanie nakładających się boxów i zwrócenie BoundingBox dla całej grupy
    return getBoxForWholeGroup(mergeOverlayingBoundingBoxes(boxes))
}

fun getBoxForWholeGroup(groups: List<List<AngledBoundingBox>>): List<RotatedBoundingBox> {
    val result = mutableListOf<RotatedBoundingBox>()

    for (group in groups) {
        // Łączenie wszystkich konturów w grupie
        val completeContourArray = group.flatMap { it.contours.toList() }.toTypedArray()
        val completeContourMat = MatOfPoint(*completeContourArray)

        // Dopasowanie minimalnego prostokąta obrotowego
        val box = Imgproc.minAreaRect(MatOfPoint2f(*completeContourMat.toArray()))

        // Tworzymy RotatedBoundingBox
        result.add(RotatedBoundingBox(box, completeContourMat))
    }

    return result
}
