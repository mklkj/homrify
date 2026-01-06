package com.github.mklkj.homrify.ocr

import kotlin.math.roundToInt

object Constants {

    const val numberOfLinesOnAStaff = 5
    const val maxNumberOfLedgerLines = 4
    const val staffLineSegmentXTolerance = 10
    const val minimumConnectionsToFormCombinedStaff = 1
    const val durationOfQuarter = 16
    const val imageNoiseLimit = 50
    const val staffPositionTolerance = 50
    const val maxAngleForLinesToBeParallel = 5
    const val noteheadSizeRatio = 1.285714  // width / height

    // Funkcje zależne od unitSize
    fun toleranceForStaffLineDetection(unitSize: Double): Double = unitSize / 3
    fun maxLineGapSize(unitSize: Double): Double = 5 * unitSize
    fun isShortLine(unitSize: Double): Double = unitSize / 5
    fun isShortConnectedLine(unitSize: Double): Double = 2 * unitSize
    fun minHeightForBraceRough(unitSize: Double): Double = 2 * unitSize
    fun maxWidthForBraceRough(unitSize: Double): Double = 3 * unitSize
    fun minHeightForBrace(unitSize: Double): Double = 4 * unitSize
    fun toleranceForTouchingClefs(unitSize: Double): Int = (unitSize * 2).roundToInt()
    fun toleranceForStaffAtAnyPoint(unitSize: Double): Int = 0
    fun toleranceNoteGrouping(unitSize: Double): Double = 1 * unitSize
    fun barLineMaxWidth(unitSize: Double): Double = 2 * unitSize
    fun barLineMinHeight(unitSize: Double): Double = 3 * unitSize
    fun blackSpotRemovalThreshold(unitSize: Double): Double = 2 * unitSize
}
