import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:birdear/services/audio_segmentation.dart';
import 'package:birdear/services/pcm_file.dart';
import 'package:birdear/services/wav_stream_decoder.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('segmentation matches birdnetlib', () {
    test('counts full and zero-padded final windows', () {
      expect(inferenceWindowCount(0), 0);
      expect(inferenceWindowCount(kMinInferenceWindowSamples - 1), 0);
      expect(inferenceWindowCount(kMinInferenceWindowSamples), 1);
      expect(inferenceWindowCount(kInferenceWindowSamples), 1);
      expect(inferenceWindowCount(kInferenceWindowSamples + 1), 1);
      expect(
        inferenceWindowCount(
          kInferenceWindowSamples + kMinInferenceWindowSamples,
        ),
        2,
      );
      expect(inferenceWindowCount(kInferenceWindowSamples * 200), 200);
    });

    test('accepts 600 seconds and rejects longer audio', () {
      expect(isDurationWithinLimit(600), isTrue);
      expect(isDurationWithinLimit(600.25), isTrue);
      expect(isDurationWithinLimit(600.5), isFalse);
      expect(() => validateAudioDuration(601), throwsA(isA<FormatException>()));
      expect(() => validateAudioDuration(600), returnsNormally);
    });
  });

  group('bounded WAV decoding', () {
    late Directory temp;

    setUp(() async {
      temp = await Directory.systemTemp.createTemp('birdear_test_');
    });

    tearDown(() async {
      if (await temp.exists()) {
        await temp.delete(recursive: true);
      }
    });

    test('decodes 44.1 kHz stereo to 48 kHz mono PCM file', () async {
      const sourceRate = 44100;
      const seconds = 4.6;
      final frames = (sourceRate * seconds).round();
      final samples = List<double>.generate(frames, (index) {
        return 0.4 * math.sin(2 * math.pi * 440 * index / sourceRate);
      });
      final wav = _buildWav(
        sampleRate: sourceRate,
        channels: 2,
        bitsPerSample: 16,
        samples: samples,
      );
      final source = File('${temp.path}/input.wav');
      final output = '${temp.path}/out.pcm';
      await source.writeAsBytes(wav);

      final info = await decodeWavFileToPcmFile(
        sourcePath: source.path,
        outputPath: output,
      );

      expect(info.sampleRate, kTargetSampleRate);
      expect(info.durationSeconds, closeTo(seconds, 0.05));
      expect(inferenceWindowCount(info.sampleCount), 2);

      final reader = await PcmWindowReader.open(
        output,
        sampleCount: info.sampleCount,
      );
      final full = await reader.readWindow(0, kInferenceWindowSamples);
      expect(full.length, kInferenceWindowSamples);

      final finalStart = kInferenceWindowSamples;
      final remainder = await reader.readWindow(
        finalStart,
        kInferenceWindowSamples,
      );
      expect(
        remainder.length,
        greaterThanOrEqualTo(kMinInferenceWindowSamples),
      );
      expect(remainder.length, lessThan(kInferenceWindowSamples));
      await reader.close();

      final padded = Float32List(kInferenceWindowSamples)
        ..setRange(0, remainder.length, remainder);
      for (var i = remainder.length; i < padded.length; i++) {
        expect(padded[i], 0);
      }
    });

    test('rejects audio shorter than 1.5 seconds', () async {
      const sourceRate = 48000;
      final wav = _buildWav(
        sampleRate: sourceRate,
        channels: 1,
        bitsPerSample: 16,
        samples: List<double>.filled(sourceRate ~/ 2, 0.1),
      );
      final source = File('${temp.path}/short.wav');
      await source.writeAsBytes(wav);

      final info = await decodeWavFileToPcmFile(
        sourcePath: source.path,
        outputPath: '${temp.path}/short.pcm',
      );

      expect(inferenceWindowCount(info.sampleCount), 0);
    });

    test('resampler produces the expected sample count', () async {
      final resampler = StreamingMonoResampler(
        sourceSampleRate: 44100,
        targetSampleRate: 48000,
      );
      final input = Float32List.fromList(
        List<double>.generate(44100, (index) => index.toDouble() / 44100),
      );
      final first = resampler.addBlock(input);
      final tail = resampler.finish();
      expect(first.length + tail.length, closeTo(48000, 2));
    });
  });
}

Uint8List _buildWav({
  required int sampleRate,
  required int channels,
  required int bitsPerSample,
  required List<double> samples,
}) {
  final bytesPerSample = bitsPerSample ~/ 8;
  final dataSize = samples.length * bytesPerSample * channels;
  final bytes = Uint8List(44 + dataSize);
  final data = ByteData.sublistView(bytes);

  _writeAscii(bytes, 0, 'RIFF');
  data.setUint32(4, 36 + dataSize, Endian.little);
  _writeAscii(bytes, 8, 'WAVE');
  _writeAscii(bytes, 12, 'fmt ');
  data.setUint32(16, 16, Endian.little);
  data.setUint16(20, 1, Endian.little);
  data.setUint16(22, channels, Endian.little);
  data.setUint32(24, sampleRate, Endian.little);
  data.setUint32(28, sampleRate * channels * bytesPerSample, Endian.little);
  data.setUint16(32, channels * bytesPerSample, Endian.little);
  data.setUint16(34, bitsPerSample, Endian.little);
  _writeAscii(bytes, 36, 'data');
  data.setUint32(40, dataSize, Endian.little);

  var offset = 44;
  for (final sample in samples) {
    final value = (sample * 32768).round().clamp(-32768, 32767);
    if (channels == 1) {
      data.setInt16(offset, value, Endian.little);
      offset += 2;
    } else {
      for (var channel = 0; channel < channels; channel++) {
        data.setInt16(offset, value, Endian.little);
        offset += 2;
      }
    }
  }

  return bytes;
}

void _writeAscii(Uint8List bytes, int offset, String value) {
  for (var index = 0; index < value.length; index++) {
    bytes[offset + index] = value.codeUnitAt(index);
  }
}
