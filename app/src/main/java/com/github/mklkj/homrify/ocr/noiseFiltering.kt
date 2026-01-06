package com.github.mklkj.homrify.ocr

import com.github.mklkj.homrify.ocr.segmentation.InputPredictions
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.imgproc.Imgproc
import kotlin.math.ceil

fun filterPredictions(prediction: InputPredictions): InputPredictions {
    val staffScaled = Mat()
    prediction.staff.convertTo(staffScaled, CvType.CV_8UC1, 255.0)

    val mask = createNoiseGrid(staffScaled) ?: return prediction

    fun applyMask(src: Mat): Mat {
        val dst = Mat().apply {
            Core.bitwise_and(src, src, this, mask)
        }
        return dst
    }

    return InputPredictions(
        original = applyMask(prediction.original),
        preprocessed = applyMask(prediction.preprocessed),
        notehead = applyMask(prediction.notehead),
        symbols = applyMask(prediction.symbols),
        staff = applyMask(prediction.staff),
        clefsKeys = applyMask(prediction.clefsKeys),
        stemsRest = applyMask(prediction.stemsRest)
    )
}


fun estimateNoise(gray: Mat): Double {
    val h = gray.rows()
    val w = gray.cols()

    // maska Laplacian-like
    val mask = Mat(3, 3, CvType.CV_64F)
    mask.put(0, 0, 1.0, -2.0, 1.0)
    mask.put(1, 0, -2.0, 4.0, -2.0)
    mask.put(2, 0, 1.0, -2.0, 1.0)

    val filtered = Mat()
    Imgproc.filter2D(gray, filtered, CvType.CV_64F, mask)

    val absMat = Mat()
    Core.absdiff(filtered, Scalar(0.0), absMat)  // |filtered|
    val sum = Core.sumElems(absMat).`val`[0]
    absMat.release()
    filtered.release()
    mask.release()

    return sum / (h * w)
}


fun createNoiseGrid(gray: Mat): Mat? {
    val imgHeight = gray.rows()
    val imgWidth = gray.cols()
    val m = imgHeight / 20
    val n = imgWidth / 20

    val debugImage = Mat()
    Imgproc.cvtColor(gray, debugImage, Imgproc.COLOR_GRAY2BGR)

    val mask = Mat.zeros(gray.size(), CvType.CV_8UC1)

    val grid = createGrid(gray, m, n)
    val (filteredCells, totalCells) = applyNoiseFilter(grid, mask, debugImage, m, n)

    // TODO
//    if (debug.debug) {
//        debug.writeImage("noise_crop", debugImage)
//    }

    return handleFilterResults(filteredCells, totalCells, mask)
}

fun createGrid(gray: Mat, m: Int, n: Int): Array<DoubleArray> {
    val imgHeight = gray.rows()
    val imgWidth = gray.cols()
    val rows = ceil(imgHeight.toDouble() / m).toInt()
    val cols = ceil(imgWidth.toDouble() / n).toInt()
    val grid = Array(rows) { DoubleArray(cols) }

    for ((i, y1) in (0 until imgHeight step m).withIndex()) {
        for ((j, x1) in (0 until imgWidth step n).withIndex()) {
            val y2 = minOf(y1 + m, imgHeight)
            val x2 = minOf(x1 + n, imgWidth)
            val tile = gray.submat(y1, y2, x1, x2)
            val noise = estimateNoise(tile)
            grid[i][j] = noise
            tile.release()
        }
    }

    return grid
}

fun applyNoiseFilter(
    grid: Array<DoubleArray>,
    mask: Mat,
    debugImage: Mat,
    m: Int,
    n: Int
): Pair<Int, Int> {
    val imgHeight = mask.rows()
    val imgWidth = mask.cols()
    var filteredCells = 0
    var totalCells = 0

    for ((i, y1) in (0 until imgHeight step m).withIndex()) {
        for ((j, x1) in (0 until imgWidth step n).withIndex()) {
            val y2 = minOf(y1 + m, imgHeight)
            val x2 = minOf(x1 + n, imgWidth)
            val noise = grid[i][j]
            val neighbors = getNeighbors(grid, i, j)
            val anyNeighborAboveLimit = neighbors.any { it > Constants.imageNoiseLimit }

            if (noise > Constants.imageNoiseLimit && anyNeighborAboveLimit) {
                Imgproc.rectangle(
                    debugImage,
                    Point(x1.toDouble(), y1.toDouble()),
                    Point(x2.toDouble(), y2.toDouble()),
                    Scalar(0.0, 255.0, 255.0)
                )
                filteredCells++
            } else {
                mask.submat(y1, y2, x1, x2).setTo(Scalar(255.0))
                Imgproc.rectangle(
                    debugImage,
                    Point(x1.toDouble(), y1.toDouble()),
                    Point(x2.toDouble(), y2.toDouble()),
                    Scalar(0.0, 255.0, 0.0)
                )
            }

            Imgproc.putText(
                debugImage,
                String.format("%.2f", noise),
                Point((x1 + n / 2).toDouble(), (y1 + m / 2).toDouble()),
                Imgproc.FONT_HERSHEY_PLAIN,
                1.0,
                Scalar(0.0, 0.0, 255.0)
            )
            totalCells++
        }
    }

    return Pair(filteredCells, totalCells)
}

fun getNeighbors(grid: Array<DoubleArray>, i: Int, j: Int): List<Double> {
    val neighbors = mutableListOf<Double>()
    if (i > 0) neighbors.add(grid[i - 1][j])
    if (j > 0) neighbors.add(grid[i][j - 1])
    if (i < grid.size - 1) neighbors.add(grid[i + 1][j])
    if (j < grid[0].size - 1) neighbors.add(grid[i][j + 1])
    return neighbors
}

fun handleFilterResults(filteredCells: Int, totalCells: Int, mask: Mat): Mat? {
    val half = 0.5
    return when {
        filteredCells.toDouble() / totalCells > half -> {
            System.err.println("Would filter more than 50% of the image with $filteredCells of $totalCells cells, skipping noise filtering")
            null
        }

        filteredCells > 0 -> {
            System.err.println("Filtered $filteredCells of $totalCells cells")
            mask
        }

        else -> null
    }
}
