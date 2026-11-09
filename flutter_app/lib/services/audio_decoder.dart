import 'dart:math' as math;
import 'dart:typed_data';

import 'audio_segmentation.dart';

enum AudioContainer { wav, compressed, unknown }

const int _resampleZeroCrossings = 12;
const int _resamplePhases = 1024;
const double _kaiserBeta = 8.6;

bool looksLikeWav(Uint8List bytes) {
  if (bytes.length < 12) return false;
  return _fourCc(bytes, 0) == 'RIFF' && _fourCc(bytes, 8) == 'WAVE';
}

bool looksLikeCompressed(Uint8List bytes) {
  if (bytes.length >= 3 &&
      bytes[0] == 0x49 &&
      bytes[1] == 0x44 &&
      bytes[2] == 0x33) {
    return true;
  }
  if (bytes.length >= 2 && bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0) {
    return true;
  }
  if (bytes.length >= 4 && _fourCc(bytes, 0) == 'fLaC') {
    return true;
  }
  if (bytes.length >= 4 && _fourCc(bytes, 0) == 'OggS') {
    return true;
  }
  if (bytes.length >= 8 && _fourCc(bytes, 4) == 'ftyp') {
    return true;
  }
  return false;
}

AudioContainer detectAudioContainer({
  required String extension,
  Uint8List? header,
}) {
  if (header != null && header.isNotEmpty) {
    if (looksLikeWav(header)) return AudioContainer.wav;
    if (looksLikeCompressed(header)) return AudioContainer.compressed;
  }

  switch (extension.toLowerCase()) {
    case 'wav':
      return AudioContainer.wav;
    case 'mp3':
    case 'm4a':
    case 'aac':
    case 'flac':
    case 'ogg':
      return AudioContainer.compressed;
    default:
      return AudioContainer.unknown;
  }
}

/// Decodes a RIFF/WAVE file into mono float samples at [targetSampleRate].
///
/// PCM 8/16/24/32-bit, IEEE float 32/64-bit, WAVE_FORMAT_EXTENSIBLE,
/// mono/stereo/multichannel input, and non-48 kHz sample rates are supported.
Float32List decodeWavToMono48k(
  Uint8List bytes, {
  int targetSampleRate = kTargetSampleRate,
}) {
  final info = _parseWav(bytes);
  final frameSize = info.blockAlign > 0
      ? info.blockAlign
      : info.channels * (info.bitsPerSample ~/ 8);
  if (frameSize <= 0) {
    throw const FormatException('Invalid WAV block alignment.');
  }

  final frameCount = info.dataLength ~/ frameSize;
  if (frameCount <= 0) {
    throw const FormatException('WAV audio data is empty or malformed.');
  }

  final data = ByteData.sublistView(bytes);
  final bytesPerSample = info.bitsPerSample ~/ 8;
  final mono = Float32List(frameCount);

  for (var frame = 0; frame < frameCount; frame++) {
    final frameOffset = info.dataOffset + frame * frameSize;
    var sum = 0.0;
    for (var channel = 0; channel < info.channels; channel++) {
      sum += _readWavSample(
        data,
        frameOffset + channel * bytesPerSample,
        info.audioFormat,
        info.bitsPerSample,
      );
    }
    mono[frame] = sum / info.channels;
  }

  if (info.sampleRate == targetSampleRate) return mono;
  return resampleMonoTo(mono, info.sampleRate, targetSampleRate);
}

/// Band-limited Kaiser-windowed sinc resampler.
Float32List resampleMonoTo(
  Float32List input,
  int sourceSampleRate,
  int targetSampleRate,
) {
  if (input.isEmpty || sourceSampleRate <= 0 || targetSampleRate <= 0) {
    return input;
  }
  if (sourceSampleRate == targetSampleRate) return input;

  final ratio = targetSampleRate / sourceSampleRate;
  final outputLength = math.max(1, (input.length * ratio).round());
  final cutoff = math.min(1.0, ratio);
  final halfWidth = math.max(1, (_resampleZeroCrossings / cutoff).ceil());
  final taps = halfWidth * 2;
  final i0Beta = _besselI0(_kaiserBeta);

  final table = List<Float32List>.generate(_resamplePhases, (phase) {
    final fraction = phase / _resamplePhases;
    final weights = Float32List(taps);
    var sum = 0.0;
    for (var tap = 0; tap < taps; tap++) {
      final k = tap - halfWidth + 1;
      final x = (k - fraction) * cutoff;
      final sinc = x.abs() < 1e-12
          ? 1.0
          : math.sin(math.pi * x) / (math.pi * x);
      final normalized = x / _resampleZeroCrossings;
      final window = normalized.abs() <= 1.0
          ? _besselI0(_kaiserBeta * math.sqrt(1.0 - normalized * normalized)) /
                i0Beta
          : 0.0;
      final value = sinc * window * cutoff;
      weights[tap] = value;
      sum += value;
    }
    if (sum.abs() > 1e-12) {
      for (var tap = 0; tap < taps; tap++) {
        weights[tap] = weights[tap] / sum;
      }
    }
    return weights;
  }, growable: false);

  final output = Float32List(outputLength);
  for (var index = 0; index < outputLength; index++) {
    final sourcePosition = index / ratio;
    final base = sourcePosition.floor();
    final fraction = sourcePosition - base;
    final phase = (fraction * _resamplePhases).floor().clamp(
      0,
      _resamplePhases - 1,
    );

    var sum = 0.0;
    var weightSum = 0.0;
    for (var tap = 0; tap < taps; tap++) {
      final k = tap - halfWidth + 1;
      final sourceIndex = base + k;
      if (sourceIndex < 0 || sourceIndex >= input.length) continue;

      final weight = table[phase][tap];
      sum += input[sourceIndex] * weight;
      weightSum += weight;
    }

    output[index] = weightSum.abs() > 1e-12 ? sum / weightSum : 0.0;
  }

  return output;
}

String _fourCc(Uint8List bytes, int offset) {
  return String.fromCharCodes(bytes.sublist(offset, offset + 4));
}

class _WavInfo {
  const _WavInfo({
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

_WavInfo _parseWav(Uint8List bytes) {
  if (bytes.length < 12 || !looksLikeWav(bytes)) {
    throw const FormatException('The selected file is not a valid WAV.');
  }

  final header = ByteData.sublistView(bytes);

  int? audioFormat;
  int? channels;
  int? sampleRate;
  int? bitsPerSample;
  int? blockAlign;
  int? dataOffset;
  int? dataLength;

  var offset = 12;
  while (offset + 8 <= bytes.length) {
    final chunkId = _fourCc(bytes, offset);
    final chunkSize = header.getUint32(offset + 4, Endian.little);
    final chunkStart = offset + 8;
    final chunkEnd = chunkStart + chunkSize;

    if (chunkEnd > bytes.length) {
      throw const FormatException('WAV file contains an incomplete chunk.');
    }

    if (chunkId == 'fmt ') {
      if (chunkSize < 16) {
        throw const FormatException('Invalid WAV format chunk.');
      }
      var format = header.getUint16(chunkStart, Endian.little);
      if (format == 0xFFFE && chunkSize >= 40) {
        format = header.getUint16(chunkStart + 24, Endian.little);
      }
      audioFormat = format;
      channels = header.getUint16(chunkStart + 2, Endian.little);
      sampleRate = header.getUint32(chunkStart + 4, Endian.little);
      blockAlign = header.getUint16(chunkStart + 12, Endian.little);
      bitsPerSample = header.getUint16(chunkStart + 14, Endian.little);
    } else if (chunkId == 'data') {
      dataOffset = chunkStart;
      dataLength = chunkSize;
    }

    offset = chunkEnd + (chunkSize.isOdd ? 1 : 0);
  }

  if (audioFormat == null ||
      channels == null ||
      sampleRate == null ||
      bitsPerSample == null ||
      dataOffset == null ||
      dataLength == null) {
    throw const FormatException('WAV file is missing required chunks.');
  }

  if (channels <= 0 || sampleRate <= 0 || dataLength <= 0) {
    throw const FormatException('WAV audio data is empty or malformed.');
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

  return _WavInfo(
    audioFormat: audioFormat,
    channels: channels,
    sampleRate: sampleRate,
    bitsPerSample: bitsPerSample,
    blockAlign: blockAlign ?? 0,
    dataOffset: dataOffset,
    dataLength: dataLength,
  );
}

double _readWavSample(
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

double _besselI0(double value) {
  var sum = 1.0;
  var term = 1.0;
  final half = value / 2.0;
  var k = 1;
  while (k < 64) {
    term *= (half / k) * (half / k);
    sum += term;
    if (term < 1e-12 * sum) break;
    k++;
  }
  return sum;
}
