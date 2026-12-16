package com.example.birdear

import android.content.Context
import android.media.MediaCodec
import android.media.MediaDataSource
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import java.io.BufferedOutputStream
import java.io.FileOutputStream
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

class AudioDurationExceededException(message: String) : IOException(message)

class AudioDecodeCancelledException(message: String) : IOException(message)

/**
 * Decodes an audio file with Android's MediaExtractor/MediaCodec and streams
 * mono 48 kHz Float32 PCM into a temporary cache file. The decoded waveform is
 * never returned across the MethodChannel as one large array.
 */
class AudioDecoder(private val context: Context) {
    companion object {
        private const val ENCODING_PCM_8BIT = 3
        private const val ENCODING_PCM_16BIT = 2
        private const val ENCODING_PCM_FLOAT = 4
        private const val ENCODING_PCM_24BIT_PACKED = 21
        private const val ENCODING_PCM_32BIT = 22

        private const val DEQUEUE_TIMEOUT_US = 10_000L
        private const val MAX_IDLE_DRAINS = 500

        private const val RESAMPLE_ZERO_CROSSINGS = 12
        private const val RESAMPLE_PHASES = 1024
        private const val KAISER_BETA = 8.6

        @Volatile
        private var cancelRequested = false

        fun beginRequest() {
            cancelRequested = false
        }

        fun requestCancel() {
            cancelRequested = true
        }
    }

    private data class OutputInfo(
        val sampleRate: Int,
        val channels: Int,
        val encoding: Int,
    )

    fun decodeToPcmFile(
        path: String?,
        uri: String?,
        bytes: ByteArray?,
        outputPath: String,
        targetSampleRate: Int = 48000,
        maxDurationSeconds: Double = 600.25,
    ): Map<String, Any> {
        if (targetSampleRate <= 0) {
            throw IllegalArgumentException("Invalid target sample rate: $targetSampleRate")
        }
        if (outputPath.isBlank()) {
            throw IllegalArgumentException("No PCM output path was provided.")
        }

        val maxOutputSamples = ceil(maxDurationSeconds * targetSampleRate).toLong()

        var extractor: MediaExtractor? = null
        var codec: MediaCodec? = null
        var codecStarted = false
        var writer: PcmFileWriter? = null

        var outputInfo: OutputInfo? = null
        var resampler: StreamingResampler? = null
        var firstSourceRate = 0
        var firstSourceChannels = 0

        val pcmWriter = PcmFileWriter(outputPath)
        writer = pcmWriter

        fun finishResampler() {
            val pending = resampler?.finish()
            if (pending != null && pending.isNotEmpty()) {
                pcmWriter.write(pending)
            }
            resampler = null
        }

        fun ensurePipeline(info: OutputInfo) {
            val current = outputInfo
            if (current != null &&
                (current.sampleRate != info.sampleRate ||
                    current.channels != info.channels ||
                    current.encoding != info.encoding)
            ) {
                finishResampler()
                outputInfo = null
            }

            if (outputInfo == null) {
                outputInfo = info
                if (info.sampleRate != targetSampleRate) {
                    resampler = StreamingResampler(info.sampleRate, targetSampleRate)
                }
                if (firstSourceRate == 0) {
                    firstSourceRate = info.sampleRate
                    firstSourceChannels = info.channels
                }
            }
        }

        fun feed(values: FloatArray) {
            if (cancelRequested) {
                throw AudioDecodeCancelledException("Analysis was cancelled.")
            }
            if (values.isEmpty()) return
            val info = outputInfo ?: return
            val converted = if (info.sampleRate == targetSampleRate) {
                values
            } else {
                resampler?.add(values) ?: values
            }
            if (converted.isNotEmpty()) {
                pcmWriter.write(converted)
            }
            if (pcmWriter.totalSamples > maxOutputSamples) {
                throw AudioDurationExceededException(
                    "Audio is longer than the 10-minute maximum (600 seconds).",
                )
            }
        }

        try {
            extractor = MediaExtractor()
            setDataSource(extractor, path, uri, bytes)

            val trackIndex = findAudioTrack(extractor)
            if (trackIndex < 0) {
                throw IOException("The selected file does not contain an audio track.")
            }
            extractor.selectTrack(trackIndex)

            val inputFormat = extractor.getTrackFormat(trackIndex)
            val mime = inputFormat.getString(MediaFormat.KEY_MIME)
                ?: throw IOException("The selected audio track has no MIME type.")
            if (!mime.startsWith("audio/")) {
                throw IOException("Unsupported track type: $mime")
            }

            codec = MediaCodec.createDecoderByType(mime)
            codec.configure(inputFormat, null, null, 0)
            codec.start()
            codecStarted = true

            val bufferInfo = MediaCodec.BufferInfo()
            var inputDone = false
            var outputDone = false
            var idleDrains = 0

            while (!outputDone) {
                if (!inputDone) {
                    val inputIndex = codec.dequeueInputBuffer(DEQUEUE_TIMEOUT_US)
                    if (inputIndex >= 0) {
                        val inputBuffer = codec.getInputBuffer(inputIndex)
                            ?: throw IOException("The audio decoder returned no input buffer.")
                        inputBuffer.clear()

                        val sampleSize = extractor.readSampleData(inputBuffer, 0)
                        if (sampleSize < 0) {
                            codec.queueInputBuffer(
                                inputIndex,
                                0,
                                0,
                                0,
                                MediaCodec.BUFFER_FLAG_END_OF_STREAM,
                            )
                            inputDone = true
                        } else {
                            codec.queueInputBuffer(
                                inputIndex,
                                0,
                                sampleSize,
                                extractor.sampleTime,
                                0,
                            )
                            extractor.advance()
                        }
                    }
                }

                val outputIndex = codec.dequeueOutputBuffer(bufferInfo, DEQUEUE_TIMEOUT_US)
                when {
                    outputIndex == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                        idleDrains++
                        if (inputDone && idleDrains > MAX_IDLE_DRAINS) {
                            throw IOException("The audio decoder stopped producing output.")
                        }
                    }

                    outputIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        idleDrains = 0
                        finishResampler()
                        outputInfo = null
                        ensurePipeline(readOutputInfo(codec.outputFormat))
                    }

                    outputIndex == MediaCodec.INFO_OUTPUT_BUFFERS_CHANGED -> {
                        idleDrains = 0
                    }

                    outputIndex >= 0 -> {
                        idleDrains = 0
                        if (outputInfo == null) {
                            ensurePipeline(readOutputInfo(codec.outputFormat))
                        }
                        val info = outputInfo
                            ?: throw IOException("The audio decoder did not report an output format.")

                        val outputBuffer = codec.getOutputBuffer(outputIndex)
                        if (outputBuffer != null && bufferInfo.size > 0) {
                            feed(readMono(outputBuffer, bufferInfo, info))
                        }

                        codec.releaseOutputBuffer(outputIndex, false)
                        if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                            outputDone = true
                        }
                    }
                }
            }

            finishResampler()
            val sampleCount = pcmWriter.close()
            writer = null

            if (sampleCount <= 0) {
                throw IOException("The audio file produced no PCM samples.")
            }

            val durationSeconds = sampleCount.toDouble() / targetSampleRate
            if (durationSeconds > maxDurationSeconds) {
                throw AudioDurationExceededException(
                    "Audio is longer than the 10-minute maximum (600 seconds).",
                )
            }

            return hashMapOf(
                "pcmPath" to outputPath,
                "sampleCount" to sampleCount,
                "sampleRate" to targetSampleRate,
                "sourceSampleRate" to if (firstSourceRate > 0) firstSourceRate else targetSampleRate,
                "sourceChannels" to max(1, firstSourceChannels),
                "durationSeconds" to durationSeconds,
                "decoder" to "MediaCodec",
            )
        } catch (error: Throwable) {
            if (error is IOException) throw error
            throw IOException(error.message ?: error.javaClass.simpleName, error)
        } finally {
            try {
                writer?.closeQuietly()
            } catch (_: Throwable) {
            }
            if (codecStarted) {
                try {
                    codec?.stop()
                } catch (_: Throwable) {
                }
            }
            try {
                codec?.release()
            } catch (_: Throwable) {
            }
            try {
                extractor?.release()
            } catch (_: Throwable) {
            }
        }
    }

    private fun setDataSource(
        extractor: MediaExtractor,
        path: String?,
        uri: String?,
        bytes: ByteArray?,
    ) {
        val safePath = path?.trim().orEmpty()
        val safeUri = uri?.trim().orEmpty()

        when {
            safePath.startsWith("content://") || safePath.startsWith("file://") -> {
                extractor.setDataSource(context, Uri.parse(safePath), null)
            }

            safePath.isNotEmpty() -> {
                extractor.setDataSource(safePath)
            }

            safeUri.isNotEmpty() -> {
                extractor.setDataSource(context, Uri.parse(safeUri), null)
            }

            bytes != null && bytes.isNotEmpty() -> {
                extractor.setDataSource(ByteArrayMediaDataSource(bytes))
            }

            else -> {
                throw IllegalArgumentException("No audio file path, URI, or bytes were provided.")
            }
        }
    }

    private fun findAudioTrack(extractor: MediaExtractor): Int {
        for (index in 0 until extractor.trackCount) {
            val format = extractor.getTrackFormat(index)
            val mime = format.getString(MediaFormat.KEY_MIME) ?: continue
            if (mime.startsWith("audio/")) return index
        }
        return -1
    }

    private fun readOutputInfo(format: MediaFormat): OutputInfo {
        val sampleRate = if (format.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
            format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
        } else {
            0
        }
        val channels = if (format.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
            format.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
        } else {
            0
        }
        val encoding = if (format.containsKey(MediaFormat.KEY_PCM_ENCODING)) {
            format.getInteger(MediaFormat.KEY_PCM_ENCODING)
        } else {
            ENCODING_PCM_16BIT
        }

        if (sampleRate <= 0) {
            throw IOException("The audio decoder reported an invalid sample rate.")
        }
        if (channels <= 0) {
            throw IOException("The audio decoder reported an invalid channel count.")
        }

        return OutputInfo(sampleRate = sampleRate, channels = channels, encoding = encoding)
    }

    private fun readMono(
        buffer: ByteBuffer,
        bufferInfo: MediaCodec.BufferInfo,
        info: OutputInfo,
    ): FloatArray {
        buffer.order(ByteOrder.LITTLE_ENDIAN)
        val start = bufferInfo.offset
        val size = bufferInfo.size
        val channels = info.channels

        val bytesPerSample = when (info.encoding) {
            ENCODING_PCM_8BIT -> 1
            ENCODING_PCM_16BIT -> 2
            ENCODING_PCM_24BIT_PACKED -> 3
            ENCODING_PCM_32BIT, ENCODING_PCM_FLOAT -> 4
            else -> throw IOException("Unsupported decoded PCM encoding: ${info.encoding}")
        }

        val frameSize = bytesPerSample * channels
        val frames = size / frameSize
        if (frames <= 0) return FloatArray(0)

        val output = FloatArray(frames)
        for (frame in 0 until frames) {
            val frameOffset = start + frame * frameSize
            var sum = 0.0f

            for (channel in 0 until channels) {
                val offset = frameOffset + channel * bytesPerSample
                sum += readSample(buffer, offset, info.encoding)
            }

            output[frame] = sum / channels
        }
        return output
    }

    private fun readSample(buffer: ByteBuffer, offset: Int, encoding: Int): Float {
        return when (encoding) {
            ENCODING_PCM_8BIT -> {
                val value = buffer.get(offset).toInt() and 0xFF
                (value - 128) / 128.0f
            }

            ENCODING_PCM_16BIT -> {
                buffer.getShort(offset) / 32768.0f
            }

            ENCODING_PCM_24BIT_PACKED -> {
                val b0 = buffer.get(offset).toInt() and 0xFF
                val b1 = buffer.get(offset + 1).toInt() and 0xFF
                val b2 = buffer.get(offset + 2).toInt() and 0xFF
                var value = b0 or (b1 shl 8) or (b2 shl 16)
                if ((value and 0x800000) != 0) {
                    value = value or 0xFF000000.toInt()
                }
                value / 8388608.0f
            }

            ENCODING_PCM_32BIT -> {
                buffer.getInt(offset) / 2147483648.0f
            }

            ENCODING_PCM_FLOAT -> {
                buffer.getFloat(offset)
            }

            else -> 0.0f
        }
    }

    /**
     * Streaming band-limited Kaiser-windowed sinc resampler. Only the FIR
     * history needed by future output samples is retained.
     */
    private class StreamingResampler(
        private val sourceRate: Int,
        private val targetRate: Int,
    ) {
        private val ratio = targetRate.toDouble() / sourceRate.toDouble()
        private val cutoff = min(1.0, ratio)
        private val halfWidth = max(1, ceil(RESAMPLE_ZERO_CROSSINGS / cutoff).toInt())
        private val taps = halfWidth * 2
        private val table = Array(RESAMPLE_PHASES) { FloatArray(taps) }

        private var history = FloatArray(max(1 shl 16, taps * 8))
        private var historySize = 0
        private var historyStart = 0L
        private var totalInput = 0L
        private var nextOutput = 0L

        init {
            val i0Beta = besselI0(KAISER_BETA)
            for (phase in 0 until RESAMPLE_PHASES) {
                val fraction = phase.toDouble() / RESAMPLE_PHASES
                var sum = 0.0
                for (tap in 0 until taps) {
                    val k = tap - halfWidth + 1
                    val x = (k - fraction) * cutoff
                    val sinc = if (abs(x) < 1e-12) 1.0 else sin(PI * x) / (PI * x)
                    val normalized = x / RESAMPLE_ZERO_CROSSINGS
                    val window = if (abs(normalized) <= 1.0) {
                        besselI0(KAISER_BETA * sqrt(1.0 - normalized * normalized)) / i0Beta
                    } else {
                        0.0
                    }
                    val value = sinc * window * cutoff
                    table[phase][tap] = value.toFloat()
                    sum += value
                }
                if (abs(sum) > 1e-12) {
                    for (tap in 0 until taps) {
                        table[phase][tap] = (table[phase][tap] / sum).toFloat()
                    }
                }
            }
        }

        fun add(input: FloatArray): FloatArray {
            append(input)
            totalInput += input.size
            return produce(finalPass = false)
        }

        fun finish(): FloatArray {
            return produce(finalPass = true)
        }

        private fun produce(finalPass: Boolean): FloatArray {
            val expected = if (finalPass) {
                max(1L, Math.round(totalInput * ratio))
            } else {
                -1L
            }
            val builder = FloatBufferBuilder(if (finalPass) 4096 else max(4096, historySize))

            while (true) {
                if (finalPass) {
                    if (nextOutput >= expected) break
                } else {
                    val base = floor(nextOutput / ratio).toLong()
                    if (base + halfWidth >= totalInput) break
                }

                builder.add(emit(nextOutput))
                nextOutput++
            }

            if (!finalPass) trim()
            return builder.toFloatArray()
        }

        private fun emit(outputIndex: Long): Float {
            val position = outputIndex / ratio
            val base = floor(position).toLong()
            val fraction = position - base
            val phase = (fraction * RESAMPLE_PHASES).toInt()
                .coerceIn(0, RESAMPLE_PHASES - 1)

            var sum = 0.0
            var weightSum = 0.0
            for (tap in 0 until taps) {
                val k = tap - halfWidth + 1
                val sourceIndex = base + k
                if (sourceIndex < 0 || sourceIndex >= totalInput) continue

                val relative = sourceIndex - historyStart
                if (relative < 0 || relative >= historySize) continue

                val weight = table[phase][tap]
                sum += history[relative.toInt()] * weight
                weightSum += weight
            }

            return if (abs(weightSum) > 1e-12) {
                (sum / weightSum).toFloat()
            } else {
                0.0f
            }
        }

        private fun append(input: FloatArray) {
            if (input.isEmpty()) return
            val required = historySize + input.size
            if (required > history.size) {
                var capacity = history.size
                while (capacity < required) {
                    capacity *= 2
                }
                history = history.copyOf(capacity)
            }
            System.arraycopy(input, 0, history, historySize, input.size)
            historySize = required
        }

        private fun trim() {
            if (nextOutput >= (totalInput * ratio).toLong()) return
            val nextBase = floor(nextOutput / ratio).toLong()
            val keepFrom = max(0L, nextBase - halfWidth + 1)
            if (keepFrom <= historyStart) return

            val remove = min(keepFrom - historyStart, historySize.toLong()).toInt()
            if (remove <= 0) return
            if (remove < historySize) {
                System.arraycopy(history, remove, history, 0, historySize - remove)
            }
            historySize -= remove
            historyStart += remove
        }

        private fun besselI0(value: Double): Double {
            var sum = 1.0
            var term = 1.0
            val half = value / 2.0
            var k = 1
            while (k < 64) {
                term *= (half / k) * (half / k)
                sum += term
                if (term < 1e-12 * sum) break
                k++
            }
            return sum
        }
    }

    private class PcmFileWriter(path: String) {
        private val output = BufferedOutputStream(FileOutputStream(path), 1 shl 16)
        private val buffer = ByteArray(1 shl 16)
        private val byteBuffer = ByteBuffer.wrap(buffer).order(ByteOrder.LITTLE_ENDIAN)
        private var bufferedBytes = 0
        private var writtenSamples = 0L
        private var closed = false

        val totalSamples: Long
            get() = writtenSamples + bufferedBytes / 4

        fun write(values: FloatArray) {
            for (value in values) {
                if (bufferedBytes + 4 > buffer.size) {
                    flushBuffer()
                }
                byteBuffer.putFloat(bufferedBytes, value)
                bufferedBytes += 4
            }
        }

        private fun flushBuffer() {
            if (bufferedBytes <= 0) return
            output.write(buffer, 0, bufferedBytes)
            writtenSamples += bufferedBytes / 4
            bufferedBytes = 0
        }

        fun close(): Long {
            if (!closed) {
                closed = true
                flushBuffer()
                output.flush()
                output.close()
            }
            return writtenSamples
        }

        fun closeQuietly() {
            if (closed) return
            closed = true
            try {
                flushBuffer()
                output.flush()
            } catch (_: Throwable) {
            }
            try {
                output.close()
            } catch (_: Throwable) {
            }
        }
    }

    private class FloatBufferBuilder(initialCapacity: Int = 1 shl 12) {
        private var data = FloatArray(max(16, initialCapacity))
        private var size = 0

        fun add(value: Float) {
            if (size == data.size) {
                data = data.copyOf(data.size * 2)
            }
            data[size++] = value
        }

        fun toFloatArray(): FloatArray = data.copyOf(size)
    }

    private class ByteArrayMediaDataSource(private val data: ByteArray) : MediaDataSource() {
        override fun readAt(position: Long, buffer: ByteArray, offset: Int, size: Int): Int {
            if (position < 0 || position >= data.size) return -1
            val remaining = data.size - position
            val toRead = min(size.toLong(), remaining).toInt()
            System.arraycopy(data, position.toInt(), buffer, offset, toRead)
            return toRead
        }

        override fun getSize(): Long = data.size.toLong()

        override fun close() {
            // The byte array is owned by the caller.
        }
    }
}
