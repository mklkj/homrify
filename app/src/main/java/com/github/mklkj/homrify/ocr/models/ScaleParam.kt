package com.github.mklkj.homrify.ocr.models

data class ScaleParam(
    val srcWidth: Int,
    val srcHeight: Int,
    val dstWidth: Int,
    val dstHeight: Int,
    val ratioWidth: Float,
    val ratioHeight: Float,
)
