import 'dart:convert';
import 'dart:io';
import 'dart:isolate';
import 'dart:math';
import 'dart:typed_data';

import 'package:flutter/services.dart';
import 'package:flutter_litert/native.dart';

import '../models/audio_input.dart';
import '../models/detection_result.dart';
import '../models/offline_engine_status.dart';
import '../config/detection_config.dart';
import 'analysis_control.dart';
import 'audio_decoder.dart';
import 'audio_segmentation.dart';
import 'audio_workspace.dart';
import 'native_audio_decoder.dart';
import 'pcm_file.dart';
import 'wav_stream_decoder.dart';

class AnalysisProgress {
  const AnalysisProgress({
    required this.phase,
    this.fraction,
    this.completedSegments = 0,
    this.totalSegments = 0,
  });

  final String phase;
  final double? fraction;
  final int completedSegments;
  final int totalSegments;
}

class OfflineInferenceService {
  static const String _countNote =
      'Counts describe separate stretches of calling, not individual birds.';

  static bool _analysisActive = false;

  Interpreter? _birdnet;
  Interpreter? _head;
  List<String> _classes = [];
  List<int> _birdnetIndices = [];
  Future<void>? _loading;

  Future<void> _ensureLoaded() async {
    if (_birdnet != null && _head != null) return;
    _loading ??= _loadModels();
    await _loading;
  }

  Future<void> _loadModels() async {
    try {
      final mappingText = await rootBundle.loadString(
        'assets/models/birdnet_mapping.json',
      );
      final mapping = jsonDecode(mappingText) as Map<String, dynamic>;

      _classes = (mapping['classes'] as List).cast<String>();
      _birdnetIndices = (mapping['birdnet_indices'] as List)
          .map((value) => (value as num).toInt())
          .toList();

      if (_classes.length != 66 || _birdnetIndices.length != 66) {
        throw StateError('Invalid BirdNET species mapping.');
      }

      _birdnet = await Interpreter.fromAsset(
        'assets/models/birdnet_v2.4_dual_output_fp32.tflite',
      );
      _head = await Interpreter.fromAsset('assets/models/segment_head.tflite');

      final birdInputs = _birdnet!.getInputTensors();
      final birdOutputs = _birdnet!.getOutputTensors();
      final headInputs = _head!.getInputTensors();
      final headOutputs = _head!.getOutputTensors();

      if (birdInputs.length != 1 ||
          birdInputs.first.shape.fold<int>(1, (a, b) => a * b) !=
              kInferenceWindowSamples) {
        throw StateError('Unexpected BirdNET input tensor shape.');
      }

      if (birdOutputs.length != 2 ||
          !birdOutputs.any(
            (t) => t.shape.fold<int>(1, (a, b) => a * b) == 6522,
          ) ||
          !birdOutputs.any(
            (t) => t.shape.fold<int>(1, (a, b) => a * b) == 1024,
          )) {
        throw StateError('Unexpected BirdNET output tensor shapes.');
      }

      if (headInputs.length != 1 ||
          headInputs.first.shape.fold<int>(1, (a, b) => a * b) != 1024 ||
          headOutputs.length != 1 ||
          headOutputs.first.shape.fold<int>(1, (a, b) => a * b) != 66) {
        throw StateError('Unexpected classifier tensor shapes.');
      }

      if (_birdnetIndices.any((index) => index < 0 || index >= 6522)) {
        throw StateError('BirdNET mapping contains an invalid output index.');
      }
    } catch (_) {
      _birdnet?.close();
      _head?.close();
      _birdnet = null;
      _head = null;
      _loading = null;
      rethrow;
    }
  }

  Future<OfflineEngineStatus> checkReadiness() async {
    final mappingText = await rootBundle.loadString(
      'assets/models/birdnet_mapping.json',
    );
    final mapping = jsonDecode(mappingText) as Map<String, dynamic>;
    final classes = (mapping['classes'] as List).cast<String>();
    final indices = (mapping['birdnet_indices'] as List)
        .map((value) => (value as num).toInt())
        .toList();

    if (classes.length != 66 || indices.length != 66) {
      throw StateError('Invalid BirdNET species mapping.');
    }
    if (indices.any((index) => index < 0 || index >= 6522)) {
      throw StateError('BirdNET mapping contains an invalid output index.');
    }

    final metaText = await rootBundle.loadString(
      'assets/models/model_meta.json',
    );
    final meta = jsonDecode(metaText);
    if (meta is! Map<String, dynamic> ||
        meta['num_classes'] is! num ||
        (meta['num_classes'] as num).toInt() != classes.length) {
      throw StateError('Offline model metadata does not match the mapping.');
    }

    return OfflineEngineStatus(
      ready: true,
      classCount: classes.length,
      birdnetMappedClasses: indices.where((index) => index >= 0).length,
      params: const {
        'w_birdnet': DetectionConfig.birdnetWeight,
        't_high': DetectionConfig.highThreshold,
        't_low': DetectionConfig.lowThreshold,
        'merge_gap': DetectionConfig.mergeGapSeconds,
      },
    );
  }

  Future<DetectionResult> analyze(
    AudioInput input, {
    void Function(AnalysisProgress progress)? onProgress,
    AnalysisCancellationToken? cancellationToken,
  }) async {
    if (_analysisActive) {
      throw const FormatException(
        'Another analysis is already running. Please wait for it to finish.',
      );
    }
    _analysisActive = true;

    AudioWorkspace? workspace;
    try {
      workspace = await AudioWorkspace.create();
      onProgress?.call(const AnalysisProgress(phase: 'Decoding audio...'));
      final pcm = await _prepareAudio(
        input,
        workspace,
        cancellationToken: cancellationToken,
      );

      _throwIfCancelled(cancellationToken);
      validateAudioDuration(pcm.durationSeconds);

      final segmentCount = inferenceWindowCount(pcm.sampleCount);
      if (segmentCount == 0) {
        throw const FormatException(
          'Audio must be at least 1.5 seconds long to identify birds.',
        );
      }

      onProgress?.call(
        AnalysisProgress(
          phase: 'Loading BirdNET...',
          fraction: 0.12,
          totalSegments: segmentCount,
        ),
      );
      await _ensureLoaded();
      _throwIfCancelled(cancellationToken);

      return await _runInference(
        pcm,
        input.displayName,
        segmentCount,
        onProgress: onProgress,
        cancellationToken: cancellationToken,
      );
    } finally {
      try {
        await AudioWorkspace.deleteAppOwnedRecording(input.path);
      } finally {
        await workspace?.dispose();
        _analysisActive = false;
      }
    }
  }

  Future<PcmFileInfo> _prepareAudio(
    AudioInput input,
    AudioWorkspace workspace, {
    AnalysisCancellationToken? cancellationToken,
  }) async {
    final container = await _resolveContainer(input);
    if (container == AudioContainer.unknown) {
      throw FormatException(
        'Unsupported audio format ".${input.extension}". '
        'Use a WAV or MP3 recording.',
      );
    }

    final outputPath = workspace.newPcmPath();
    PcmFileInfo? pcm;

    if (Platform.isAndroid) {
      try {
        final native = await NativeAudioDecoder().decodeToPcmFile(
          input,
          outputPath: outputPath,
          targetSampleRate: kTargetSampleRate,
          maxDurationSeconds: kMaxDecodedDurationSeconds,
        );
        pcm = PcmFileInfo(
          path: native.path,
          sampleCount: native.sampleCount,
          sampleRate: native.sampleRate,
        );
      } on AudioTooLongException {
        rethrow;
      } on AnalysisCancelledException {
        rethrow;
      } on UnsupportedError {
        // Fall through to the Dart WAV path when possible.
      } catch (error) {
        _throwIfCancelled(cancellationToken);
        if (container != AudioContainer.wav) {
          if (error is FormatException) rethrow;
          throw FormatException('Could not decode the audio file: $error');
        }
      }
    }

    if (pcm == null) {
      if (container != AudioContainer.wav) {
        throw const FormatException(
          'MP3 and compressed audio decoding is only available on Android.',
        );
      }

      final path = input.path;
      if (path == null ||
          path.isEmpty ||
          path.startsWith('content://') ||
          path.startsWith('file://')) {
        throw const FormatException(
          'The selected WAV file is unavailable for decoding.',
        );
      }

      pcm = await Isolate.run(
        () => decodeWavFileToPcmFile(
          sourcePath: path,
          outputPath: outputPath,
          targetSampleRate: kTargetSampleRate,
          maxDurationSeconds: kMaxDecodedDurationSeconds,
        ),
      );
    }

    final decoded = pcm;
    if (decoded == null) {
      throw const FormatException('The selected audio file is unavailable.');
    }

    _throwIfCancelled(cancellationToken);
    validateAudioDuration(decoded.durationSeconds);

    if (decoded.sampleCount < kMinInferenceWindowSamples) {
      throw const FormatException(
        'Audio must be at least 1.5 seconds long to identify birds.',
      );
    }

    return decoded;
  }

  Future<DetectionResult> _runInference(
    PcmFileInfo pcm,
    String sourceName,
    int segmentCount, {
    void Function(AnalysisProgress progress)? onProgress,
    AnalysisCancellationToken? cancellationToken,
  }) async {
    final birdnetOutputs = _birdnet!.getOutputTensors();
    final logitsIndex = birdnetOutputs.indexWhere(
      (t) => t.shape.fold<int>(1, (a, b) => a * b) == 6522,
    );
    final embeddingIndex = birdnetOutputs.indexWhere(
      (t) => t.shape.fold<int>(1, (a, b) => a * b) == 1024,
    );

    if (logitsIndex < 0 || embeddingIndex < 0) {
      throw StateError('Could not identify BirdNET output tensors.');
    }

    final logits = Float32List(6522);
    final embedding = Float32List(1024);
    final normalized = Float32List(1024);
    final headOutput = Float32List(66);
    final window = Float32List(kInferenceWindowSamples);

    final scores = List<Float32List>.generate(
      segmentCount,
      (_) => Float32List(66),
      growable: false,
    );

    final reader = await PcmWindowReader.open(
      pcm.path,
      sampleCount: pcm.sampleCount,
    );
    final birdnetIsolate = await IsolateInterpreter.create(
      address: _birdnet!.address,
      debugName: 'BirdEarBirdNet',
    );
    final headIsolate = await IsolateInterpreter.create(
      address: _head!.address,
      debugName: 'BirdEarHead',
    );

    try {
      for (var segment = 0; segment < segmentCount; segment++) {
        _throwIfCancelled(cancellationToken);

        final start = segment * kInferenceWindowSamples;
        final available = await reader.readWindow(
          start,
          kInferenceWindowSamples,
        );
        if (available.isEmpty) {
          throw const FormatException(
            'The decoded audio ended before all segments could be analyzed.',
          );
        }

        window.setRange(0, available.length, available);
        if (available.length < kInferenceWindowSamples) {
          window.fillRange(available.length, kInferenceWindowSamples, 0);
        }

        await birdnetIsolate.runForMultipleInputs(
          [
            [window],
          ],
          {logitsIndex: logits, embeddingIndex: embedding},
        );

        var normSquared = 0.0;
        for (final value in embedding) {
          normSquared += value * value;
        }
        final norm = sqrt(normSquared);

        if (norm > 0) {
          for (var i = 0; i < 1024; i++) {
            normalized[i] = embedding[i] / norm;
          }
        } else {
          normalized.fillRange(0, 1024, 0);
        }

        await headIsolate.run(normalized, headOutput);

        for (var species = 0; species < 66; species++) {
          final rawLogit = logits[_birdnetIndices[species]].clamp(-15.0, 15.0);
          final birdnetProbability = 1.0 / (1.0 + exp(-rawLogit));

          final headProbability = headOutput[species].clamp(0.0, 1.0);

          scores[segment][species] = DetectionConfig.fuse(
            birdnetProbability,
            headProbability,
          ).clamp(0.0, 1.0);
        }

        onProgress?.call(
          AnalysisProgress(
            phase: 'Analyzing segment ${segment + 1} of $segmentCount...',
            fraction: 0.12 + 0.88 * ((segment + 1) / segmentCount),
            completedSegments: segment + 1,
            totalSegments: segmentCount,
          ),
        );
        _throwIfCancelled(cancellationToken);
      }
    } finally {
      await reader.close();
      await birdnetIsolate.close();
      await headIsolate.close();
    }

    return _buildResult(scores, segmentCount, sourceName, pcm.durationSeconds);
  }

  void _throwIfCancelled(AnalysisCancellationToken? token) {
    if (token?.isCancelled == true) {
      throw const AnalysisCancelledException();
    }
  }

  Future<AudioContainer> _resolveContainer(AudioInput input) async {
    final header = await _readHeader(input);
    return detectAudioContainer(extension: input.extension, header: header);
  }

  Future<Uint8List?> _readHeader(AudioInput input) async {
    final bytes = input.bytes;
    if (bytes != null && bytes.isNotEmpty) {
      return Uint8List.sublistView(bytes, 0, min(12, bytes.length));
    }

    final path = input.path;
    if (path == null ||
        path.isEmpty ||
        path.startsWith('content://') ||
        path.startsWith('file://') ||
        path.startsWith('blob:')) {
      return null;
    }

    try {
      final file = File(path);
      final reader = await file.open();
      try {
        final length = await reader.length();
        final headerLength = min(12, length);
        if (headerLength <= 0) return null;
        return await reader.read(headerLength);
      } finally {
        await reader.close();
      }
    } catch (_) {
      return null;
    }
  }

  DetectionResult _buildResult(
    List<Float32List> scores,
    int segmentCount,
    String sourceName,
    double durationSeconds,
  ) {
    final peaks = Float64List(66);
    for (final row in scores) {
      for (var species = 0; species < 66; species++) {
        if (row[species] > peaks[species]) {
          peaks[species] = row[species];
        }
      }
    }

    final ranked = List<int>.generate(66, (i) => i)
      ..sort((a, b) => peaks[b].compareTo(peaks[a]));

    final predictions = ranked.take(5).map((index) {
      return {'species': _classes[index], 'confidence': peaks[index]};
    }).toList();

    final detected = <Map<String, dynamic>>[];

    for (var species = 0; species < 66; species++) {
      if (peaks[species] < DetectionConfig.highThreshold) continue;

      final events = <Map<String, dynamic>>[];

      for (var segment = 0; segment < segmentCount; segment++) {
        final confidence = scores[segment][species];
        if (confidence < DetectionConfig.lowThreshold) continue;

        final startTime = segment * 3.0;
        final endTime = startTime + 3.0;

        if (events.isNotEmpty &&
            startTime - (events.last['end_time'] as double) <=
                DetectionConfig.mergeGapSeconds) {
          final previous = events.last;
          previous['end_time'] = endTime;
          if (confidence > (previous['confidence'] as double)) {
            previous['confidence'] = confidence;
          }
          previous['segments'] = (previous['segments'] as int) + 1;
        } else {
          events.add({
            'start_time': startTime,
            'end_time': endTime,
            'confidence': confidence,
            'segments': 1,
            'windows': 1,
          });
        }
      }

      final qualifyingEvents = events
          .where(
            (event) =>
                (event['confidence'] as double) >=
                DetectionConfig.highThreshold,
          )
          .toList();

      if (qualifyingEvents.isEmpty) continue;

      final confidence = qualifyingEvents
          .map((event) => event['confidence'] as double)
          .reduce(max);

      detected.add({
        'species': _classes[species],
        'event_count': qualifyingEvents.length,
        'estimated_count': qualifyingEvents.length,
        'count_note': _countNote,
        'confidence': confidence,
        'events': qualifyingEvents,
      });
    }

    detected.sort(
      (a, b) =>
          (b['confidence'] as double).compareTo(a['confidence'] as double),
    );

    final resultJson = {
      'predictions': predictions,
      'species_detected': detected,
      'no_confident_detection': detected.isEmpty,
      'total_approximate_count': detected.fold<int>(
        0,
        (sum, item) => sum + (item['estimated_count'] as int),
      ),
      'count_note': _countNote,
      'duration_seconds': durationSeconds,
    };

    return DetectionResult.fromJson(
      resultJson,
      sourceName: sourceName,
      analyzedAt: DateTime.now(),
    );
  }
}
