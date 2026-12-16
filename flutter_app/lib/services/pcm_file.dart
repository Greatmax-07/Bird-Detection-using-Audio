import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'audio_segmentation.dart';

class PcmFileInfo {
  const PcmFileInfo({
    required this.path,
    required this.sampleCount,
    required this.sampleRate,
  });

  final String path;
  final int sampleCount;
  final int sampleRate;

  double get durationSeconds => sampleCount / sampleRate;
}

/// Writes interleaved-free mono Float32 little-endian PCM to a temporary file.
class PcmFileWriter {
  PcmFileWriter._(this._file, this.sampleRate)
    : _buffer = Float32List(_flushSamples);

  static const int _flushSamples = 16384;

  final RandomAccessFile _file;
  final int sampleRate;
  final Float32List _buffer;

  int _buffered = 0;
  int _written = 0;
  bool _closed = false;

  int get sampleCount => _written + _buffered;

  static Future<PcmFileWriter> open(
    String path, {
    int sampleRate = kTargetSampleRate,
  }) async {
    final file = await File(path).open(mode: FileMode.write);
    return PcmFileWriter._(file, sampleRate);
  }

  Future<void> addBlock(Float32List values) async {
    var offset = 0;
    while (offset < values.length) {
      final available = _flushSamples - _buffered;
      final count = math.min(available, values.length - offset);
      _buffer.setRange(_buffered, _buffered + count, values, offset);
      _buffered += count;
      offset += count;
      if (_buffered == _flushSamples) {
        await _flush();
      }
    }
  }

  Future<void> _flush() async {
    if (_buffered == 0) return;
    final bytes = Uint8List(_buffered * 4);
    final data = ByteData.sublistView(bytes);
    for (var index = 0; index < _buffered; index++) {
      data.setFloat32(index * 4, _buffer[index], Endian.little);
    }
    await _file.writeFrom(bytes);
    _written += _buffered;
    _buffered = 0;
  }

  Future<PcmFileInfo> close() async {
    if (!_closed) {
      _closed = true;
      await _flush();
      await _file.close();
    }
    return PcmFileInfo(
      path: _file.path,
      sampleCount: _written,
      sampleRate: sampleRate,
    );
  }

  Future<void> abort() async {
    if (_closed) return;
    _closed = true;
    try {
      await _file.close();
    } catch (_) {
      // Best effort while unwinding an error.
    }
  }
}

/// Reads 3-second inference windows from a PCM cache file without loading the
/// whole waveform into memory.
class PcmWindowReader {
  PcmWindowReader._(this._file, this.sampleCount);

  final RandomAccessFile _file;
  final int sampleCount;

  static Future<PcmWindowReader> open(
    String path, {
    required int sampleCount,
  }) async {
    final file = await File(path).open();
    return PcmWindowReader._(file, sampleCount);
  }

  Future<Float32List> readWindow(int startSample, int maxSamples) async {
    final available = sampleCount - startSample;
    final count = math.min(maxSamples, math.max(0, available));
    if (count <= 0) return Float32List(0);

    final byteCount = count * 4;
    final bytes = Uint8List(byteCount);
    await _file.setPosition(startSample * 4);

    var read = 0;
    while (read < byteCount) {
      final result = await _file.readInto(bytes, read, byteCount);
      if (result <= 0) break;
      read += result;
    }

    final completeBytes = read - (read % 4);
    final samples = Float32List(completeBytes ~/ 4);
    final data = ByteData.sublistView(bytes, 0, completeBytes);
    for (var index = 0; index < samples.length; index++) {
      samples[index] = data.getFloat32(index * 4, Endian.little);
    }
    return samples;
  }

  Future<void> close() async {
    await _file.close();
  }
}

/// Streaming version of the band-limited Kaiser-windowed sinc resampler in
/// `audio_decoder.dart`. It keeps only the FIR history needed by the next
/// output sample.
class StreamingMonoResampler {
  StreamingMonoResampler({
    required this.sourceSampleRate,
    required this.targetSampleRate,
  }) : ratio = targetSampleRate / sourceSampleRate,
       cutoff = math.min(1.0, targetSampleRate / sourceSampleRate),
       halfWidth = math.max(
         1,
         (12 / math.min(1.0, targetSampleRate / sourceSampleRate)).ceil(),
       ) {
    taps = halfWidth * 2;
    table = _buildTable();
    _history = Float32List(math.max(65536, taps * 8));
  }

  static const int _phases = 1024;
  static const double _kaiserBeta = 8.6;

  final int sourceSampleRate;
  final int targetSampleRate;
  final double ratio;
  final double cutoff;
  final int halfWidth;
  late final int taps;
  late final List<Float32List> table;

  late Float32List _history;
  int _historySize = 0;
  int _historyStart = 0;
  int _totalInput = 0;
  int _nextOutput = 0;

  List<Float32List> _buildTable() {
    final i0Beta = _besselI0(_kaiserBeta);
    return List<Float32List>.generate(_phases, (phase) {
      final fraction = phase / _phases;
      final weights = Float32List(taps);
      var sum = 0.0;
      for (var tap = 0; tap < taps; tap++) {
        final k = tap - halfWidth + 1;
        final x = (k - fraction) * cutoff;
        final sinc = x.abs() < 1e-12
            ? 1.0
            : math.sin(math.pi * x) / (math.pi * x);
        final normalized = x / 12;
        final window = normalized.abs() <= 1.0
            ? _besselI0(
                    _kaiserBeta * math.sqrt(1.0 - normalized * normalized),
                  ) /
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
  }

  Float32List addBlock(Float32List input) {
    _append(input);
    _totalInput += input.length;
    return _produce(finalPass: false);
  }

  Float32List finish() {
    return _produce(finalPass: true);
  }

  Float32List _produce({required bool finalPass}) {
    final expected = finalPass
        ? math.max(1, (_totalInput * ratio).round())
        : -1;
    final output = <double>[];

    while (true) {
      if (finalPass) {
        if (_nextOutput >= expected) break;
      } else {
        final base = (_nextOutput / ratio).floor();
        if (base + halfWidth >= _totalInput) break;
      }

      output.add(_emit(_nextOutput));
      _nextOutput++;
    }

    if (!finalPass) _trim();
    return Float32List.fromList(output);
  }

  double _emit(int outputIndex) {
    final position = outputIndex / ratio;
    final base = position.floor();
    final fraction = position - base;
    final phase = (fraction * _phases).floor().clamp(0, _phases - 1);

    var sum = 0.0;
    var weightSum = 0.0;
    for (var tap = 0; tap < taps; tap++) {
      final k = tap - halfWidth + 1;
      final sourceIndex = base + k;
      if (sourceIndex < 0 || sourceIndex >= _totalInput) continue;

      final relative = sourceIndex - _historyStart;
      if (relative < 0 || relative >= _historySize) continue;

      final weight = table[phase][tap];
      sum += _history[relative] * weight;
      weightSum += weight;
    }

    return weightSum.abs() > 1e-12 ? sum / weightSum : 0.0;
  }

  void _append(Float32List input) {
    if (input.isEmpty) return;
    final required = _historySize + input.length;
    if (required > _history.length) {
      var capacity = _history.length;
      while (capacity < required) {
        capacity *= 2;
      }
      final grown = Float32List(capacity);
      grown.setRange(0, _historySize, _history);
      _history = grown;
    }
    _history.setRange(_historySize, required, input);
    _historySize = required;
  }

  void _trim() {
    if (_nextOutput >= (_totalInput * ratio)) return;
    final nextBase = (_nextOutput / ratio).floor();
    final keepFrom = math.max(0, nextBase - halfWidth + 1);
    if (keepFrom <= _historyStart) return;

    final remove = math.min(keepFrom - _historyStart, _historySize);
    if (remove <= 0) return;
    if (remove < _historySize) {
      _history.setRange(0, _historySize - remove, _history, remove);
    }
    _historySize -= remove;
    _historyStart += remove;
  }

  static double _besselI0(double value) {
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
}
