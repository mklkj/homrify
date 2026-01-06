package com.github.mklkj.homrify.ocr.segmentation

import org.opencv.core.Mat

class SegmentationResult(
    val staff: Mat,
    val symbols: Mat,
    val stemsRests: Mat,
    val notehead: Mat,
    val clefsKeys: Mat,
)


data class InputPredictions(
    val original: Mat,
    val preprocessed: Mat,
    val notehead: Mat,
    val symbols: Mat,
    val staff: Mat,
    val clefsKeys: Mat,
    val stemsRest: Mat,
)

data class PredictedSymbols(
    val noteheads: List<BoundingEllipse>,
    val staffFragments: List<RotatedBoundingBox>,
    val clefsKeys: List<RotatedBoundingBox>,
    val stemsRest: List<RotatedBoundingBox>,
    val barLines: List<RotatedBoundingBox>,
)
