package com.github.mklkj.homrify.ocr.segmentation

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.res.AssetManager
import android.graphics.Bitmap
import com.github.mklkj.homrify.ocr.resizeImage
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import timber.log.Timber
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.system.measureTimeMillis

class Segnet(
    private val ortEnv: OrtEnvironment,
    assetManager: AssetManager,
    segName: String
) {

    private val session: OrtSession
    private val inputName: String
    private val outputName: String

    init {
        val modelBytes = assetManager
            .open(segName)
            .readBytes()

        session = ortEnv.createSession(modelBytes)
        inputName = session.inputNames.first()
        outputName = session.outputNames.first()
    }

    fun runSegNet(patches: List<Mat>): List<Mat> {
        val outputMats = mutableListOf<Mat>()

        for (patch in patches) {
            val H = patch.rows()
            val W = patch.cols()
            val C = patch.channels()  // np. 3 dla BGR


            // 1️⃣ Konwersja do CV_32F, niezależnie od typu wejściowego
            val patchFloat = Mat()
            patch.convertTo(patchFloat, CvType.CV_32FC(C), 1.0)

            // Konwersja Mat -> FloatArray HWC
            val matFloat = FloatArray(H * W * C)
            patchFloat.get(0, 0, matFloat)

            // Transpozycja HWC -> CHW i dodanie batch dim [1, C, H, W]
            val inputArray = Array(1) { Array(C) { Array(H) { FloatArray(W) } } }
            for (c in 0 until C) {
                for (i in 0 until H) {
                    for (j in 0 until W) {
                        val idxHWC = i * W * C + j * C + c
                        inputArray[0][c][i][j] = matFloat[idxHWC]
                    }
                }
            }

            // Tworzenie tensora ONNX
            val inputName = session.inputNames.iterator().next()
            val tensor = OnnxTensor.createTensor(ortEnv, inputArray)

            // Uruchomienie modelu
            val result = session.run(mapOf(inputName to tensor))
            val output = result[0].value as Array<Array<Array<FloatArray>>> // [1, numClasses, H, W]

            // argmax po kanałach -> Mat 8-bitowy
            val outputMat = Mat(H, W, CvType.CV_8UC1)
            val numClasses = output[0].size
            val vals = FloatArray(numClasses)
            for (i in 0 until H) {
                for (j in 0 until W) {
                    for (c in 0 until numClasses) {
                        vals[c] = output[0][c][i][j]
                    }
                    val maxIdx = vals.indices.maxByOrNull { vals[it] } ?: 0
                    outputMat.put(i, j, byteArrayOf(maxIdx.toByte()))
                }
            }

            outputMats.add(outputMat)

            // Zwolnienie tensora
            tensor.close()
            result.forEach {
                it.value.close()
            }
        }

        return outputMats
    }
}

fun extract(
    preprocessed: Mat,
    enableCache: Boolean,
    useGpuInference: Boolean,
    batchSize: Int = 8,
    stepSize: Int = -1,
    winSize: Int = 320,
    segnet: Segnet,
): SegmentationResult {
    val (staff, symbols, stemsRests, notehead, clefsKeys) = inference(
        model = segnet,
        image = preprocessed,
        useGpuInference = useGpuInference,
        batchSize = batchSize,
        stepSize = stepSize,
        winSize = winSize,
    )

//    val originalImage = resizeImage(preprocessed) // todo

    return SegmentationResult(
        staff = staff,
        symbols = symbols,
        stemsRests = stemsRests,
        notehead = notehead,
        clefsKeys = clefsKeys
    )
}

/**
 * Inference function for the segmentation model.
 *     Args:
 *         image_org(NDArray): Array of the input image
 *         batch_size(int): Mainly for speeding up GPU performance. Minimal impact on CPU speed.
 *         step_size(int): How far the window moves between to input images.
 *         win_size(int): Debug only.
 *
 *     Returns:
 *         ExtractResult class.
 */
private fun inference(
    image: Mat,
    useGpuInference: Boolean,
    batchSize: Int,
    stepSize: Int,
    winSize: Int,
    model: Segnet
): List<Mat> {
    Timber.i("Starting Inference.")

    // Konwersja szaro -> BGR
    val imageOrg = image
    val imageBgr = Mat()
    Imgproc.cvtColor(imageOrg, imageBgr, Imgproc.COLOR_GRAY2BGR)

    val channels = ArrayList<Mat>()
    Core.split(imageBgr, channels)

    val h = imageOrg.rows()
    val w = imageOrg.cols()
    val data = mutableListOf<Mat>()
    val batch = mutableListOf<Mat>()

    val step = if (stepSize < 0) winSize / 2 else stepSize

    for (yLoop in 0 until h step step) {
        val y = if (yLoop + winSize > h) h - winSize else yLoop
        for (xLoop in 0 until w step step) {
            val x = if (xLoop + winSize > w) w - winSize else xLoop
            val hop = imageBgr.submat(y, y + winSize, x, x + winSize)
            batch.add(hop)

            if (batch.size == batchSize) {
                // Tu wywołaj model na batchu
                val batchOut = model.runSegNet(batch)
                for (out in batchOut) {
                    data.add(out)
                }
                batch.clear()
            }
        }
    }

    if (batch.isNotEmpty()) {
        val batchOut = model.runSegNet(batch)
        for (out in batchOut) {
            data.add(out)
        }
    }
    Timber.i("Segnet Inference time: {perf_counter()- t0}; batch_size of {batch_size}")

    val merged = mergePatches(data, h, w, winSize, step)

    val stemsRests = binaryMask(merged, 1)
    val notehead = binaryMask(merged, 2)
    val clefsKeys = binaryMask(merged, 3)
    val staff = binaryMask(merged, 4)
    val symbols = binaryMask(merged, 5)
    Timber.i("after merge")

    return listOf(staff, symbols, stemsRests, notehead, clefsKeys)
}

fun mergePatches(
    patches: List<Mat>,
    fullHeight: Int,
    fullWidth: Int,
    winSize: Int,
    stepSize: Int
): Mat {
    val merged = Mat.zeros(fullHeight, fullWidth, CvType.CV_32FC1) // float do średniej
    val count = Mat.zeros(fullHeight, fullWidth, CvType.CV_32FC1)

    var patchIdx = 0
    for (yLoop in 0 until fullHeight step stepSize) {
        val y = if (yLoop + winSize > fullHeight) fullHeight - winSize else yLoop
        for (xLoop in 0 until fullWidth step stepSize) {
            val x = if (xLoop + winSize > fullWidth) fullWidth - winSize else xLoop

            val patch = patches[patchIdx]
            patchIdx++

            for (i in 0 until winSize) {
                for (j in 0 until winSize) {
                    val mergedVal = merged.get(y + i, x + j)[0] + patch.get(i, j)[0]
                    merged.put(y + i, x + j, mergedVal)

                    val countVal = count.get(y + i, x + j)[0] + 1.0
                    count.put(y + i, x + j, countVal)
                }
            }
        }
    }

    // Uśredniamy wartości dla nakładających się patchy
    val finalMat = Mat(fullHeight, fullWidth, CvType.CV_8UC1)
    for (i in 0 until fullHeight) {
        for (j in 0 until fullWidth) {
            val valMerged = merged.get(i, j)[0] / count.get(i, j)[0]
            finalMat.put(i, j, byteArrayOf(valMerged.toInt().toByte()))
        }
    }

    return finalMat
}

fun binaryMask(merged: Mat, layer: Int): Mat {
    val H = merged.rows()
    val W = merged.cols()
    val mask = Mat(H, W, CvType.CV_8UC1)

    for (i in 0 until H) {
        for (j in 0 until W) {
            val value = if (merged.get(i, j)[0].toInt() == layer) 1 else 0
            mask.put(i, j, byteArrayOf(value.toByte()))
        }
    }

    return mask
}
