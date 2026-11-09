import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';

import 'package:birdear/services/audio_decoder.dart';

void main() {
  group('container detection', () {
    test('detects RIFF/WAVE headers', () {
      final wav = _buildWav(
        sampleRate: 48000,
        channels: 1,
        bitsPerSample: 16,
        audioFormat: 1,
        samples: const [0.0],
      );

      expect(looksLikeWav(wav), isTrue);
      expect(
        detectAudioContainer(extension: 'bin', header: wav),
        AudioContainer.wav,
      );
    });

    test('detects compressed signatures and extensions', () {
      expect(
        looksLikeCompressed(Uint8List.fromList([0x49, 0x44, 0x33, 0x04])),
        isTrue,
      );
      expect(
        looksLikeCompressed(
          Uint8List.fromList([0, 0, 0, 0x20, 0x66, 0x74, 0x79, 0x70]),
        ),
        isTrue,
      );
      expect(detectAudioContainer(extension: 'mp3'), AudioContainer.compressed);
      expect(detectAudioContainer(extension: 'm4a'), AudioContainer.compressed);
      expect(detectAudioContainer(extension: 'xyz'), AudioContainer.unknown);
    });
  });

  group('WAV decoding', () {
    test('decodes 48 kHz mono 16-bit PCM', () {
      final source = Float32List.fromList([0, 0.5, -0.5, 1, -1]);
      final wav = _buildWav(
        sampleRate: 48000,
        channels: 1,
        bitsPerSample: 16,
        audioFormat: 1,
        samples: source,
      );

      final decoded = decodeWavToMono48k(wav);

      expect(decoded.length, source.length);
      for (var index = 0; index < source.length; index++) {
        expect(decoded[index], closeTo(source[index], 1e-4));
      }
    });

    test('downmixes stereo to mono', () {
      final wav = _buildWav(
        sampleRate: 48000,
        channels: 2,
        bitsPerSample: 16,
        audioFormat: 1,
        samples: const [1, 0, 0, 1, -1, 1],
      );

      final decoded = decodeWavToMono48k(wav);

      expect(decoded.length, 3);
      expect(decoded[0], closeTo(0.5, 1e-4));
      expect(decoded[1], closeTo(0.5, 1e-4));
      expect(decoded[2], closeTo(0.0, 1e-4));
    });

    test('decodes 24-bit PCM', () {
      final wav = _buildWav(
        sampleRate: 48000,
        channels: 1,
        bitsPerSample: 24,
        audioFormat: 1,
        samples: const [0.5, -0.5],
      );

      final decoded = decodeWavToMono48k(wav);

      expect(decoded[0], closeTo(0.5, 1e-5));
      expect(decoded[1], closeTo(-0.5, 1e-5));
    });

    test('decodes 32-bit float PCM', () {
      final wav = _buildWav(
        sampleRate: 48000,
        channels: 1,
        bitsPerSample: 32,
        audioFormat: 3,
        samples: const [0.25, -0.5, 0.75],
      );

      final decoded = decodeWavToMono48k(wav);

      expect(decoded[0], closeTo(0.25, 1e-6));
      expect(decoded[1], closeTo(-0.5, 1e-6));
      expect(decoded[2], closeTo(0.75, 1e-6));
    });

    test('resamples 11.025 kHz audio to 48 kHz', () {
      const sourceRate = 11025;
      final source = Float32List.fromList(
        List<double>.generate(
          sourceRate,
          (index) => math.sin(2 * math.pi * 440 * index / sourceRate),
        ),
      );
      final wav = _buildWav(
        sampleRate: sourceRate,
        channels: 1,
        bitsPerSample: 16,
        audioFormat: 1,
        samples: source,
      );

      final decoded = decodeWavToMono48k(wav);

      expect(decoded.length, closeTo(48000, 2));
      final rms = math.sqrt(
        decoded.fold<double>(0, (sum, value) => sum + value * value) /
            decoded.length,
      );
      expect(rms, greaterThan(0.5));
    });

    test('rejects malformed WAV data', () {
      expect(
        () => decodeWavToMono48k(Uint8List.fromList(List.filled(12, 0))),
        throwsFormatException,
      );
    });
  });

  group('resampling', () {
    test('returns input unchanged at the same rate', () {
      final input = Float32List.fromList([0.1, 0.2, 0.3]);
      expect(identical(resampleMonoTo(input, 48000, 48000), input), isTrue);
    });

    test('produces the expected length', () {
      final input = Float32List.fromList(List.filled(1000, 0.5));
      final output = resampleMonoTo(input, 22050, 48000);
      expect(output.length, closeTo(2177, 2));
    });
  });
}

Uint8List _buildWav({
  required int sampleRate,
  required int channels,
  required int bitsPerSample,
  required int audioFormat,
  required List<double> samples,
}) {
  final bytesPerSample = bitsPerSample ~/ 8;
  final dataSize = samples.length * bytesPerSample;
  final bytes = Uint8List(44 + dataSize);
  final data = ByteData.sublistView(bytes);

  _writeAscii(bytes, 0, 'RIFF');
  data.setUint32(4, 36 + dataSize, Endian.little);
  _writeAscii(bytes, 8, 'WAVE');
  _writeAscii(bytes, 12, 'fmt ');
  data.setUint32(16, 16, Endian.little);
  data.setUint16(20, audioFormat, Endian.little);
  data.setUint16(22, channels, Endian.little);
  data.setUint32(24, sampleRate, Endian.little);
  data.setUint32(28, sampleRate * channels * bytesPerSample, Endian.little);
  data.setUint16(32, channels * bytesPerSample, Endian.little);
  data.setUint16(34, bitsPerSample, Endian.little);
  _writeAscii(bytes, 36, 'data');
  data.setUint32(40, dataSize, Endian.little);

  var offset = 44;
  for (final sample in samples) {
    switch (bitsPerSample) {
      case 8:
        data.setUint8(offset, ((sample * 128) + 128).round().clamp(0, 255));
        offset += 1;
        break;
      case 16:
        data.setInt16(
          offset,
          (sample * 32768).round().clamp(-32768, 32767),
          Endian.little,
        );
        offset += 2;
        break;
      case 24:
        final value = (sample * 8388608).round().clamp(-8388608, 8388607);
        data.setUint8(offset, value & 0xFF);
        data.setUint8(offset + 1, (value >> 8) & 0xFF);
        data.setUint8(offset + 2, (value >> 16) & 0xFF);
        offset += 3;
        break;
      case 32:
        if (audioFormat == 3) {
          data.setFloat32(offset, sample, Endian.little);
        } else {
          data.setInt32(
            offset,
            (sample * 2147483648).round().clamp(-2147483648, 2147483647),
            Endian.little,
          );
        }
        offset += 4;
        break;
    }
  }

  return bytes;
}

void _writeAscii(Uint8List bytes, int offset, String value) {
  for (var index = 0; index < value.length; index++) {
    bytes[offset + index] = value.codeUnitAt(index);
  }
}
