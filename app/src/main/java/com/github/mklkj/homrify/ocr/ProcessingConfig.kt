package com.github.mklkj.homrify.ocr

data class ProcessingConfig(
    val enableDebug: Boolean = true,
    val enableCache: Boolean = false,
    val writeStaffPositions: Boolean = false,
    val readStaffPositions: Boolean = false,
    val selectedStaff: Int = -1,
    val useGpuInference: Boolean = false,
)
