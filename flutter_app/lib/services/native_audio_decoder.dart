import 'dart:io';

import 'package:flutter/services.dart';

import '../models/audio_input.dart';
import 'analysis_control.dart';
import 'pcm_file.dart';

class NativeDecodedPcm {
  const NativeDecodedPcm({
    required this.path,
    required this.sampleCount,
    required this.sampleRate,
    required this.durationSeconds,
    required this.sourceSampleRate,
    required this.sourceChannels,
  });

  final String path;
  final int sampleCount;
  final int sampleRate;
  final double durationSeconds;
  final int sourceSampleRate;
  final int sourceChannels;

  PcmFileInfo toPcmFileInfo() {
    return PcmFileInfo(
      path: path,
      sampleCount: sampleCount,
      sampleRate: sampleRate,
    );
  }
}

class AudioTooLongException extends FormatException {
  const AudioTooLongException()
    : super(
        'Audio is longer than the 10-minute maximum (600 seconds). '
        'Please select a shorter recording.',
      );
}

class NativeAudioDecoder {
  static const MethodChannel _channel = MethodChannel('birdear/audio_decoder');

  Future<NativeDecodedPcm> decodeToPcmFile(
    AudioInput input, {
    required String outputPath,
    int targetSampleRate = 48000,
    double maxDurationSeconds = 600.25,
  }) async {
    if (!Platform.isAndroid) {
      throw UnsupportedError(
        'MP3 and compressed audio decoding is only available on Android.',
      );
    }

    final arguments = <String, Object?>{
      'sampleRate': targetSampleRate,
      'outputPath': outputPath,
      'maxDurationSeconds': maxDurationSeconds,
    };

    final bytes = input.bytes;
    final hasBytes = bytes != null && bytes.isNotEmpty;

    final path = input.path;
    final isUriPath =
        path != null &&
        (path.startsWith('content://') || path.startsWith('file://'));
    if (path != null && path.isNotEmpty && !(hasBytes && isUriPath)) {
      arguments['path'] = path;
    }

    final sourceUri = input.sourceUri;
    if (sourceUri != null && sourceUri.isNotEmpty) {
      arguments['uri'] = sourceUri;
    }

    if (hasBytes) {
      arguments['bytes'] = bytes;
    }

    if (!arguments.containsKey('path') &&
        !arguments.containsKey('uri') &&
        !arguments.containsKey('bytes')) {
      throw const FormatException(
        'The selected audio file is unavailable for decoding.',
      );
    }

    Map<Object?, Object?>? result;
    try {
      result = await _channel.invokeMethod<Map<Object?, Object?>>(
        'decodeToPcmFile',
        arguments,
      );
    } on PlatformException catch (error) {
      switch (error.code) {
        case 'audio_cancelled':
          throw const AnalysisCancelledException();
        case 'audio_too_long':
          throw const AudioTooLongException();
        default:
          throw FormatException(
            error.message?.trim().isNotEmpty == true
                ? 'Could not decode the audio file: ${error.message}'
                : 'Could not decode the audio file.',
          );
      }
    } on MissingPluginException {
      throw UnsupportedError(
        'Native audio decoding is unavailable on this device.',
      );
    }

    if (result == null) {
      throw const FormatException('The native audio decoder returned no data.');
    }

    final sampleCount = _asInt(result['sampleCount']);
    if (sampleCount <= 0) {
      throw const FormatException('The decoded audio is empty.');
    }

    return NativeDecodedPcm(
      path: result['pcmPath']?.toString() ?? outputPath,
      sampleCount: sampleCount,
      sampleRate: _asInt(result['sampleRate'], targetSampleRate),
      durationSeconds: _asDouble(result['durationSeconds']),
      sourceSampleRate: _asInt(result['sourceSampleRate'], targetSampleRate),
      sourceChannels: _asInt(result['sourceChannels'], 1),
    );
  }

  static Future<void> cancelCurrent() async {
    if (!Platform.isAndroid) return;
    try {
      await _channel.invokeMethod<void>('cancelDecode');
    } catch (_) {
      // Cancellation is best effort.
    }
  }

  static int _asInt(Object? value, [int fallback = 0]) {
    if (value is num) return value.toInt();
    return int.tryParse('$value') ?? fallback;
  }

  static double _asDouble(Object? value, [double fallback = 0]) {
    if (value is num) return value.toDouble();
    return double.tryParse('$value') ?? fallback;
  }
}
