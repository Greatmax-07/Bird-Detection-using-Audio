package com.example.birdear

import android.os.Handler
import android.os.Looper
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel

class MainActivity : FlutterActivity() {
    private val audioDecoderChannel = "birdear/audio_decoder"

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)

        val mainHandler = Handler(Looper.getMainLooper())
        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, audioDecoderChannel)
            .setMethodCallHandler { call, result ->
                when (call.method) {
                    "cancelDecode" -> {
                        AudioDecoder.requestCancel()
                        result.success(null)
                    }

                    "decodeToPcmFile" -> {
                        val path = call.argument<String>("path")
                        val uri = call.argument<String>("uri")
                        val bytes = call.argument<ByteArray>("bytes")
                        val outputPath = call.argument<String>("outputPath")
                        val sampleRate = call.argument<Int>("sampleRate") ?: 48000
                        val maxDurationSeconds = call.argument<Double>("maxDurationSeconds")
                            ?: 600.25

                        if (outputPath.isNullOrBlank()) {
                            result.error(
                                "audio_decode_failed",
                                "No PCM output path was provided.",
                                null,
                            )
                            return@setMethodCallHandler
                        }

                        AudioDecoder.beginRequest()
                        Thread {
                            try {
                                val decoded = AudioDecoder(applicationContext)
                                    .decodeToPcmFile(
                                        path,
                                        uri,
                                        bytes,
                                        outputPath,
                                        sampleRate,
                                        maxDurationSeconds,
                                    )
                                mainHandler.post { result.success(decoded) }
                            } catch (error: AudioDurationExceededException) {
                                mainHandler.post {
                                    result.error("audio_too_long", error.message, null)
                                }
                            } catch (error: AudioDecodeCancelledException) {
                                mainHandler.post {
                                    result.error("audio_cancelled", error.message, null)
                                }
                            } catch (error: Throwable) {
                                val message = error.message
                                    ?.takeIf { it.isNotBlank() }
                                    ?: error.javaClass.simpleName
                                mainHandler.post {
                                    result.error("audio_decode_failed", message, null)
                                }
                            }
                        }.start()
                    }

                    else -> result.notImplemented()
                }
            }
    }
}
