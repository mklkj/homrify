package com.github.mklkj.homrify.ui

import android.graphics.BitmapFactory
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.getValue
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Modifier
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.github.mklkj.homrify.R
import com.github.mklkj.homrify.ocr.OcrEngine
import com.github.mklkj.homrify.ui.theme.HomrifyTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import timber.log.Timber

class MainActivity : ComponentActivity() {

    private val isLoading = MutableStateFlow(false)
    private var mainState = MainState()

    private var ocrEngine: OcrEngine? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()

        ocrEngine = OcrEngine(this)

        setContent {
            val scope = rememberCoroutineScope()
            val isLoading by isLoading.collectAsStateWithLifecycle()

            HomrifyTheme {
                Scaffold(modifier = Modifier.fillMaxSize()) { innerPadding ->
                    Box(Modifier.padding(innerPadding)) {
                        if (isLoading) {
                            CircularProgressIndicator()
                        } else {
                            Button(
                                onClick = {
                                    scope.launch {
                                        runDetect()
                                    }
                                }
                            ) {
                                Text(text = "Run")
                            }
                        }
                    }
                }
            }
        }
    }

    private suspend fun runDetect() {
        val bmp = BitmapFactory.decodeResource(resources, R.drawable.kotek)
        val state = mainState
        val scaleUp = state.scaleUp
        val maxSideLen = state.maxSideLen.toInt()
        val padding = state.padding.toInt()
        val boxScoreThresh = state.boxScoreThresh.toFloat()
        val boxThresh = state.boxThresh.toFloat()
        val unClipRatio = state.unClipRatio.toFloat()
        val doCls = state.doCls
        val mostCls = state.mostCls

        runCatching {
            withContext(Dispatchers.IO) {
                ocrEngine?.detect(
                    image = bmp,
                    scaleUp = scaleUp,
                    maxSideLen = maxSideLen,
                    padding = padding,
                    boxScoreThresh = boxScoreThresh,
                    boxThresh = boxThresh,
                    unClipRatio = unClipRatio,
                    doCls = doCls,
                    mostCls = mostCls
                )
            }
        }
            .onFailure { Timber.e(it) }
            .onSuccess {
                Timber.i(it.toString())
            }
    }

    override fun onDestroy() {
        super.onDestroy()
        ocrEngine?.close()
    }
}
