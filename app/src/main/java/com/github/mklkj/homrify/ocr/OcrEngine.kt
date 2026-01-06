package com.github.mklkj.homrify.ocr

import ai.onnxruntime.OrtEnvironment
import android.content.Context
import android.content.res.AssetManager
import android.graphics.Bitmap
import com.github.mklkj.homrify.ocr.models.OcrResult
import com.github.mklkj.homrify.ocr.segmentation.InputPredictions
import com.github.mklkj.homrify.ocr.segmentation.PredictedSymbols
import com.github.mklkj.homrify.ocr.segmentation.Segnet
import com.github.mklkj.homrify.ocr.segmentation.extract
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.android.Utils.matToBitmap
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import timber.log.Timber
import java.io.Closeable
import java.io.File
import java.io.FileOutputStream

class OcrEngine(
    private val context: Context,
) : Closeable {

    private val assetManager: AssetManager = context.assets

    private val ortEnv by lazy { OrtEnvironment.getEnvironment() }

    private val segnet by lazy { Segnet(ortEnv, assetManager, SEG_NAME) }

    private val det by lazy { Det(ortEnv, assetManager, DET_NAME) }

    private val cls by lazy { Cls(ortEnv, assetManager, CLS_NAME) }

    private val rec by lazy { Rec(ortEnv, assetManager, REC_NAME, KEYS_NAME) }

    init {
        if (OpenCVLoader.initDebug()) {
            Timber.i("OpenCV library found inside package.")
        } else {
            Timber.e("Internal OpenCV library not found.")
            throw UnsatisfiedLinkError("Internal OpenCV library not found.")
        }
    }

    override fun close() {
        ortEnv.close()
    }

    /**
     * 进行一次完整识别.
     * 一次完整识别包括3个步骤：1检测(det)，2方向分类(cls)，3识别(rec)
     * @param image 输入的图片
     * @param scaleUp 放大使能；禁用时只进行图片缩小，不进行放大；启用时，原图长边小于maxSideLen时会放大，原图长边大于maxSideLen时会缩小
     * @param maxSideLen 长边缩放(单位像素)，把原始图片以长边为基准等比例缩放，用于减少检测(det)耗时，0代表不缩放，如果原始图片长边小于32，则缩放到32
     * @param padding 增加白边(单位像素)，太靠近边缘的文字检测(det)效果不佳，通过增加此值来提升识别率
     * @param boxScoreThresh 文字框置信度门限，检测(det)没有正确框出所有文字时，减小此值
     * @param boxThresh 用于过滤检测过程中的噪点
     * @param unClipRatio 文字框大小倍率，越大时单个文字框越大
     * @param doCls 文字方向分类，只有图片倒置的情况下(旋转90~270度的图片)，才需要启用此项
     * @param mostCls 文字方向投票(关闭时每行方向独立，开启时以最大概率作为全文方向)，当禁用文字方向分类时，此项也不起作用
     */
    fun detect(
        image: Bitmap,
        scaleUp: Boolean,
        maxSideLen: Int,
        padding: Int,
        boxScoreThresh: Float,
        boxThresh: Float,
        unClipRatio: Float,
        doCls: Boolean,
        mostCls: Boolean
    ): OcrResult {
        val config = ProcessingConfig()
        processImage(image, config)

        TODO()
    }

    private fun processImage(image: Bitmap, config: ProcessingConfig) {
        Timber.i("Processing image")
        if (config.readStaffPositions) {
            NotImplementedError()
        } else {
            detectStaffsInImage(image, config)
        }

        TODO()
    }

    private fun detectStaffsInImage(image: Bitmap, config: ProcessingConfig) {
        val predictions = loadAndPreprocessPredictions(
            image = image,
            enableDebug = config.enableDebug,
            enableCache = config.enableCache,
            useGpuInference = config.useGpuInference,
        )

        val symbols = predictSymbols(predictions)

        val symbolsWithBrakedWideFragments = symbols.copy(
            staffFragments = symbols.staffFragments // todo break_wide_fragments
        )

        Timber.i("Found ${symbolsWithBrakedWideFragments.staffFragments.size} staff line fragments")

        // todo:
        // noteheads_with_stems
        // average_note_head_height
    }

    fun predictSymbols(predictions: InputPredictions): PredictedSymbols {
        Timber.i("Creating bounds for noteheads")
        val noteheads = createBoundingEllipses(predictions.notehead, minSize = Size(4.0, 4.0))

        Timber.i("Creating bounds for staff_fragments")
        val staffFragments = createRotatedBoundingBoxes(
            predictions.staff,
            skipMerging = true,
            minSize = Size(5.0, 1.0),
            maxSize = Size(10000.0, 100.0)
        )

        Timber.i("Creating bounds for clefs_keys")
        val clefsKeys = createRotatedBoundingBoxes(
            predictions.clefsKeys,
            minSize = Size(20.0, 40.0),
            maxSize = Size(1000.0, 1000.0)
        )

        Timber.i("Creating bounds for stems_rest")
        val stemsRest = createRotatedBoundingBoxes(predictions.stemsRest)

        Timber.i("Creating bounds for bar_lines")
        val barLineImg = prepareBarLineImage(predictions.stemsRest)
        writeImage(barLineImg, "bar_line_img")
        val barLines = createRotatedBoundingBoxes(
            barLineImg,
            skipMerging = true,
            minSize = Size(1.0, 5.0)
        )

        return PredictedSymbols(
            noteheads = noteheads,
            staffFragments = staffFragments,
            clefsKeys = clefsKeys,
            stemsRest = stemsRest,
            barLines = barLines
        )
    }

    private fun loadAndPreprocessPredictions(
        image: Bitmap,
        enableDebug: Boolean,
        enableCache: Boolean,
        useGpuInference: Boolean
    ): InputPredictions {
        val imageOrg = Mat().apply {
            Utils.bitmapToMat(image, this)
        }

        val croppedImage = autocrop(imageOrg)
        val resizedImage = resizeImage(croppedImage)
        val (preprocessed, _) = colorAdjust(resizedImage, 40)

        val predictions = getPredictions(imageOrg, preprocessed, enableCache, useGpuInference)

        val filteredPredictions = filterPredictions(predictions)
        val strongerStaffLinesPredictions = filteredPredictions.copy(
            staff = makeLinesStronger(predictions.staff, Size(1.0, 2.0)),
        )

        if (enableDebug) {
            writeImage(strongerStaffLinesPredictions.staff)
            writeImage(strongerStaffLinesPredictions.symbols, "symbols")
            writeImage(strongerStaffLinesPredictions.stemsRest, "stemsRest")
            writeImage(strongerStaffLinesPredictions.notehead, "notehead")
            writeImage(strongerStaffLinesPredictions.clefsKeys, "clefsKeys")
        }

        return strongerStaffLinesPredictions
    }

    private fun writeImage(mat: Mat, name: String = "debug_${System.currentTimeMillis()}") {
        val output = Bitmap.createBitmap(
            mat.width(),
            mat.height(),
            Bitmap.Config.ARGB_8888,
        )
        matToBitmap(mat, output)
        val file = File(context.dataDir, "$name.png")
        FileOutputStream(file).use {
            output.compress(Bitmap.CompressFormat.PNG, 100, it)
        }
    }

    private fun getPredictions(
        original: Mat,
        preprocessed: Mat,
        enableCache: Boolean,
        useGpuInference: Boolean
    ): InputPredictions {
        // TODO: WORK (PROBABLY) UNTIL THIS FRAGMENT
        val result = extract(
            segnet = segnet,
            preprocessed = preprocessed,
            stepSize = 320,
            enableCache = enableCache,
            useGpuInference = useGpuInference,
        )

        val originalImage = Mat().apply {
            Imgproc.resize(
                original,
                this,
                Size(result.staff.cols().toDouble(), result.staff.rows().toDouble()),
                0.0,
                0.0,
                Imgproc.INTER_LINEAR,
            )
        }

        val preprocessedImage = Mat().apply {
            Imgproc.resize(
                preprocessed,
                this,
                Size(result.staff.cols().toDouble(), result.staff.rows().toDouble()),
                0.0,
                0.0,
                Imgproc.INTER_LINEAR,
            )
        }

        return InputPredictions(
            original = originalImage,
            preprocessed = preprocessedImage,
            notehead = result.notehead,
            symbols = result.symbols,
            staff = result.staff,
            clefsKeys = result.clefsKeys,
            stemsRest = result.stemsRests,
        )
    }

    companion object {
        private const val SEG_NAME = "segnet_155-1240eedca553155b3c75fc9c7f643465383430a0.onnx"
        private const val DET_NAME =
            "decoder_pytorch_model_286-0daf75fea21e6ea6a865405e03a4bc7e73e9aa14.onnx"
        private const val CLS_NAME = "ch_ppocr_mobile_v2.0_cls_infer.onnx"
        private const val REC_NAME = "ch_PP-OCRv3_rec_infer.onnx"
        private const val KEYS_NAME = "ppocr_keys_v1.txt"
    }
}
