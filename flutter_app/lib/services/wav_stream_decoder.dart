import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'audio_segmentation.dart';
import 'pcm_file.dart';

/// Bounded-memory WAV decoder used when the Android media decoder cannot handle
/// a WAV variant.
///
/// The source file is read in blocks, downmixed to mono, resampled to 48 kHz
/// when necessary, and written directly to a temporary PCM cache file. Only one
/// small block and the resampler FIR history are held in memory.
Future<PcmFileInfo> decodeWavFileToPcmFile({
  required String sourcePath,
  required String outputPath,
  int targetSampleRate = kTargetSampleRate,
  double maxDurationSeconds = kMaxDecodedDurationSeconds,
  void Function(int decodedFrames)? onProgress,
}) async {
  final file = await File(sourcePath).open();
  final writer = await PcmFileWriter.open(
    outputPath,
    sampleRate: targetSampleRate,
  );
  StreamingMonoResampler? resampler;

  try {
    final length = await file.length();
    final format = await _parseWavHeader(file, length);
    if (format.channels <= 0 ||
        format.sampleRate <= 0 ||
        format.bitsPerSample <= 0 ||
        format.dataLength <= 0) {
      throw const FormatException('WAV audio data is empty or malformed.');
    }

    final frameSize = format.blockAlign > 0
        ? format.blockAlign
        : format.channels * (format.bitsPerSample ~/ 8);
    if (frameSize <= 0) {
      throw const FormatException('Invalid WAV block alignment.');
    }

    final totalFrames = format.dataLength ~/ frameSize;
    if (totalFrames <= 0) {
      throw const FormatException('WAV audio data is empty or malformed.');
    }

    final declaredDuration = totalFrames / format.sampleRate;
    validateAudioDuration(declaredDuration);

    final maxOutputSamples = (maxDurationSeconds * targetSampleRate).ceil();
    if (format.sampleRate != targetSampleRate) {
      resampler = StreamingMonoResampler(
        sourceSampleRate: format.sampleRate,
        targetSampleRate: targetSampleRate,
      );
    }

    final framesPerBlock = math.max(1, 65536 ~/ frameSize);
    final bytes = Uint8List(framesPerBlock * frameSize);
    final block = Float32List(framesPerBlock);
    final data = ByteData.sublistView(bytes);
    final bytesPerSample = format.bitsPerSample ~/ 8;

    await file.setPosition(format.dataOffset);

    var remainingBytes = totalFrames * frameSize;
    var decodedFrames = 0;

    while (remainingBytes > 0) {
      var wanted = math.min(bytes.length, remainingBytes);
      wanted -= wanted % frameSize;
      if (wanted <= 0) break;

      final read = await _readFully(file, bytes, wanted);
      if (read <= 0) break;
      final complete = read - (read % frameSize);
      if (complete <= 0) break;

      final frames = complete ~/ frameSize;
      for (var frame = 0; frame < frames; frame++) {
        final frameOffset = frame * frameSize;
        var sum = 0.0;
        for (var channel = 0; channel < format.channels; channel++) {
          sum += _readSample(
            data,
            frameOffset + channel * bytesPerSample,
            format.audioFormat,
            format.bitsPerSample,
          );
        }
        block[frame] = sum / format.channels;
      }

      final mono = Float32List.sublistView(block, 0, frames);
      if (resampler == null) {
        await writer.addBlock(mono);
      } else {
        final converted = resampler.addBlock(mono);
        if (converted.isNotEmpty) {
          await writer.addBlock(converted);
        }
      }

      decodedFrames += frames;
      remainingBytes -= complete;
      onProgress?.call(decodedFrames);

      if (writer.sampleCount > maxOutputSamples) {
        throw const FormatException(
          'Audio is longer than the 10-minute maximum (600 seconds). '
          'Please select a shorter recording.',
        );
      }
    }

    if (resampler != null) {
      final tail = resampler.finish();
      if (tail.isNotEmpty) await writer.addBlock(tail);
    }

    if (writer.sampleCount > maxOutputSamples) {
      throw const FormatException(
        'Audio is longer than the 10-minute maximum (600 seconds). '
        'Please select a shorter recording.',
      );
    }

    final info = await writer.close();
    validateAudioDuration(info.durationSeconds);
    return info;
  } catch (_) {
    await writer.abort();
    rethrow;
  } finally {
    await file.close();
  }
}

Future<int> _readFully(
  RandomAccessFile file,
  Uint8List buffer,
  int length,
) async {
  var offset = 0;
  while (offset < length) {
    final read = await file.readInto(buffer, offset, length);
    if (read <= 0) break;
    offset += read;
  }
  return offset;
}

class _WavFormat {
  const _WavFormat({
    required this.audioFormat,
    required this.channels,
    required this.sampleRate,
    required this.bitsPerSample,
    required this.blockAlign,
    required this.dataOffset,
    required this.dataLength,
  });

  final int audioFormat;
  final int channels;
  final int sampleRate;
  final int bitsPerSample;
  final int blockAlign;
  final int dataOffset;
  final int dataLength;
}

Future<_WavFormat> _parseWavHeader(RandomAccessFile file, int length) async {
  if (length < 12) {
    throw const FormatException('The selected file is not a valid WAV.');
  }

  final riff = await _readAt(file, 0, 12);
  if (_fourCc(riff, 0) != 'RIFF' || _fourCc(riff, 8) != 'WAVE') {
    throw const FormatException('The selected file is not a valid WAV.');
  }

  int? audioFormat;
  int? channels;
  int? sampleRate;
  int? bitsPerSample;
  int? blockAlign;
  int? dataOffset;
  int? dataLength;

  var offset = 12;
  while (offset + 8 <= length) {
    final header = await _readAt(file, offset, 8);
    final headerData = ByteData.sublistView(header);
    final id = _fourCc(header, 0);
    final size = headerData.getUint32(4, Endian.little);
    final chunkStart = offset + 8;
    final remaining = length - chunkStart;
    final effectiveSize = size == 0 || size > remaining ? remaining : size;
    final chunkEnd = chunkStart + effectiveSize;

    if (id == 'fmt ') {
      if (effectiveSize < 16) {
        throw const FormatException('Invalid WAV format chunk.');
      }
      final fmt = await _readAt(file, chunkStart, math.min(effectiveSize, 40));
      final data = ByteData.sublistView(fmt);
      var format = data.getUint16(0, Endian.little);
      if (format == 0xFFFE && fmt.length >= 26) {
        format = data.getUint16(24, Endian.little);
      }
      audioFormat = format;
      channels = data.getUint16(2, Endian.little);
      sampleRate = data.getUint32(4, Endian.little);
      blockAlign = data.getUint16(12, Endian.little);
      bitsPerSample = data.getUint16(14, Endian.little);
    } else if (id == 'data') {
      dataOffset = chunkStart;
      dataLength = effectiveSize;
    }

    if (audioFormat != null && dataOffset != null) break;
    if (chunkEnd <= offset) break;
    offset = chunkEnd + (effectiveSize.isOdd ? 1 : 0);
  }

  if (audioFormat == null ||
      channels == null ||
      sampleRate == null ||
      bitsPerSample == null ||
      dataOffset == null ||
      dataLength == null) {
    throw const FormatException('WAV file is missing required chunks.');
  }

  final isPcm = audioFormat == 1;
  final isFloat = audioFormat == 3;
  final supportedBits = isPcm
      ? const {8, 16, 24, 32}
      : isFloat
      ? const {32, 64}
      : const <int>{};
  if (!supportedBits.contains(bitsPerSample)) {
    throw FormatException(
      'Unsupported WAV encoding: format $audioFormat, $bitsPerSample-bit.',
    );
  }

  return _WavFormat(
    audioFormat: audioFormat,
    channels: channels,
    sampleRate: sampleRate,
    bitsPerSample: bitsPerSample,
    blockAlign: blockAlign ?? 0,
    dataOffset: dataOffset,
    dataLength: dataLength,
  );
}

Future<Uint8List> _readAt(RandomAccessFile file, int offset, int length) async {
  final bytes = Uint8List(length);
  await file.setPosition(offset);
  final read = await _readFully(file, bytes, length);
  if (read < length) {
    throw const FormatException('WAV file contains an incomplete chunk.');
  }
  return bytes;
}

double _readSample(
  ByteData data,
  int offset,
  int audioFormat,
  int bitsPerSample,
) {
  if (audioFormat == 3) {
    if (bitsPerSample == 32) return data.getFloat32(offset, Endian.little);
    if (bitsPerSample == 64) return data.getFloat64(offset, Endian.little);
  }

  switch (bitsPerSample) {
    case 8:
      return (data.getUint8(offset) - 128) / 128.0;
    case 16:
      return data.getInt16(offset, Endian.little) / 32768.0;
    case 24:
      final b0 = data.getUint8(offset);
      final b1 = data.getUint8(offset + 1);
      final b2 = data.getUint8(offset + 2);
      var value = b0 | (b1 << 8) | (b2 << 16);
      if ((value & 0x800000) != 0) {
        value |= ~0xFFFFFF;
      }
      return value / 8388608.0;
    case 32:
      return data.getInt32(offset, Endian.little) / 2147483648.0;
  }
  throw FormatException('Unsupported WAV sample width: $bitsPerSample bits.');
}

String _fourCc(Uint8List bytes, int offset) {
  return String.fromCharCodes(bytes.sublist(offset, offset + 4));
}
