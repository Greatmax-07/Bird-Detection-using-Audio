import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/services.dart' show rootBundle;
import 'package:flutter_litert/flutter_litert.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';
import 'package:path_provider/path_provider.dart';

import '../models/audio_input.dart';
import '../models/detection_result.dart';
import 'analysis_control.dart';
import 'audio_decoder.dart';
import 'audio_segmentation.dart';
import 'embedding_pooler.dart';
import 'native_audio_decoder.dart';
import 'pcm_file.dart';
import 'wav_stream_decoder.dart';

class OfflineEngineInfo {
  const OfflineEngineInfo({
    required this.ready,
    required this.numClasses,
    required this.speciesNames,
    this.error,
  });

  final bool ready;
  final int numClasses;
  final List<String> speciesNames;
  final String? error;
}

class _RawWindowHit {
  const _RawWindowHit({
    required this.species,
    required this.startTime,
    required this.endTime,
    required this.confidence,
    required this.segmentCount,
  });

  final String species;
  final double startTime;
  final double endTime;
  final double confidence;
  final int segmentCount;
}

class OfflineSvmService {
  OfflineSvmService._();
  static final OfflineSvmService instance = OfflineSvmService._();

  static const int numClasses = 83;
  static const int windowSizeSegments = 5; // 15.0 s
  static const int stepSizeSegments = 2; // 6.0 s
  static const double segmentSeconds = 3.0;
  static const double confidenceThreshold = 0.20;
  static const int topK = 5;
  static const double mergeGapSeconds = 2.0;
  static const double occurrenceGapSeconds = 15.0;

  static const String _birdnetAsset =
      'assets/models/birdnet_v2.4_dual_output_fp32.tflite';
  static const String _recordingSvmAsset = 'assets/models/recording_svm.onnx';
  static const String _windowSvmAsset = 'assets/models/window_svm.onnx';
  static const String _labelMapAsset = 'assets/models/label_map.json';

  final NativeAudioDecoder _nativeDecoder = NativeAudioDecoder();

  IsolateInterpreter? _isolateInterpreter;
  int _birdnetEmbedOutputIdx = 1;
  List<List<int>> _birdnetOutputShapes = const [];
  OrtSession? _recordingSession;
  OrtSession? _windowSession;
  List<String> _idToSpecies = const [];
  bool _initialized = false;
  Future<void>? _initFuture;

  List<String> get speciesNames => _idToSpecies;
  int get loadedClassCount => _idToSpecies.length;

  Future<void> ensureInitialized() {
    if (_initialized) return Future.value();
    return _initFuture ??= _initInternal();
  }

  Future<void> _initInternal() async {
    try {
      // 1. Load 83-class label_map.json and order species by integer ID 0..82
      final rawMap = await rootBundle.loadString(_labelMapAsset);
      final decoded = jsonDecode(rawMap) as Map<String, dynamic>;
      final ordered = List<String>.filled(decoded.length, '');
      decoded.forEach((species, idVal) {
        final idx = (idVal as num).toInt();
        if (idx >= 0 && idx < ordered.length) {
          ordered[idx] = species;
        }
      });
      _idToSpecies = ordered;

      // 2. Load BirdNET v2.4 dual-output TFLite interpreter on a dedicated worker isolate
      final options = InterpreterOptions()..threads = 4;
      final interpreter = await Interpreter.fromAsset(
        _birdnetAsset,
        options: options,
      );
      interpreter.allocateTensors();

      int embedIdx = 1;
      final outTensors = interpreter.getOutputTensors();
      final shapes = <List<int>>[];
      for (int i = 0; i < outTensors.length; i++) {
        final shape = List<int>.from(outTensors[i].shape);
        shapes.add(shape);
        if (shape.isNotEmpty && shape.last == EmbeddingPooler.embedDim) {
          embedIdx = i;
        }
      }

      _birdnetOutputShapes = shapes;
      _birdnetEmbedOutputIdx = embedIdx;
      _isolateInterpreter = await IsolateInterpreter.create(
        address: interpreter.address,
      );

      // 3. Load recording_svm.onnx and window_svm.onnx via flutter_onnxruntime
      final ort = OnnxRuntime();
      _recordingSession = await ort.createSessionFromAsset(_recordingSvmAsset);
      _windowSession = await ort.createSessionFromAsset(_windowSvmAsset);

      _initialized = true;
    } catch (e) {
      _initFuture = null;
      rethrow;
    }
  }

  Future<OfflineEngineInfo> status() async {
    try {
      await ensureInitialized();
      return OfflineEngineInfo(
        ready: true,
        numClasses: _idToSpecies.length,
        speciesNames: _idToSpecies,
      );
    } catch (e) {
      return OfflineEngineInfo(
        ready: false,
        numClasses: 0,
        speciesNames: const [],
        error: e.toString(),
      );
    }
  }

  Future<DetectionResult> predict(
    AudioInput input, {
    AnalysisCancellationToken? cancelToken,
    void Function(double progress, String stage)? onProgress,
  }) async {
    if (!input.hasData) {
      throw const FormatException('No audio data was provided.');
    }

    onProgress?.call(0.02, 'Loading acoustic models...');
    await ensureInitialized();
    if (cancelToken?.isCancelled == true) throw const AnalysisCancelledException();

    final tempDir = await getTemporaryDirectory();
    final stamp = DateTime.now().microsecondsSinceEpoch;
    final pcmCachePath = '${tempDir.path}/pakshi_pcm_$stamp.f32';
    String? tempInputFile;

    try {
      onProgress?.call(0.06, 'Decoding audio to 48 kHz mono...');
      final pcmInfo = await _decodeToPcmCache(
        input,
        pcmCachePath: pcmCachePath,
        tempDir: tempDir,
        stamp: stamp,
        onTempFileCreated: (p) => tempInputFile = p,
      );

      validateAudioDuration(pcmInfo.durationSeconds);
      final totalSegments = inferenceWindowCount(pcmInfo.sampleCount);
      if (totalSegments <= 0) {
        throw const FormatException(
          'Audio must be at least 1.5 seconds long for analysis.',
        );
      }

      // Stage 0: Extract & L2-normalize 1024-D BirdNET embeddings per 3.0 s segment
      final normalizedSegments = <Float32List>[];
      final reader = await PcmWindowReader.open(
        pcmInfo.path,
        sampleCount: pcmInfo.sampleCount,
      );
      final paddedChunk = Float32List(kInferenceWindowSamples);

      try {
        for (int segIdx = 0; segIdx < totalSegments; segIdx++) {
          if (cancelToken?.isCancelled == true) {
            throw const AnalysisCancelledException();
          }
          final startSample = segIdx * kInferenceWindowSamples;
          final rawChunk = await reader.readWindow(
            startSample,
            kInferenceWindowSamples,
          );

          paddedChunk.fillRange(0, kInferenceWindowSamples, 0.0);
          paddedChunk.setRange(0, rawChunk.length, rawChunk);

          final rawEmbed = await _extractBirdnetEmbedding(paddedChunk);
          normalizedSegments.add(EmbeddingPooler.l2Normalize(rawEmbed));

          final frac = 0.10 + 0.65 * ((segIdx + 1) / totalSegments);
          onProgress?.call(
            frac,
            'Extracting features (${segIdx + 1}/$totalSegments segments)...',
          );
        }
      } finally {
        await reader.close();
      }

      // Stage 1: Whole-recording pooling (3072-D) -> recording_svm.onnx -> Top-5
      if (cancelToken?.isCancelled == true) throw const AnalysisCancelledException();
      onProgress?.call(0.80, 'Classifying whole recording...');
      final recVector = EmbeddingPooler.poolSegments(normalizedSegments);
      final recProbs = await _runSvm(_recordingSession!, recVector);
      final topPredictions = _topKPredictions(recProbs, topK);

      // Stage 2: Sliding-window localization (window=5, step=2) -> window_svm.onnx
      if (cancelToken?.isCancelled == true) throw const AnalysisCancelledException();
      onProgress?.call(0.90, 'Localizing bird calls & estimating bouts...');
      final windowHits = await _runSlidingWindows(normalizedSegments);
      final speciesDetected = _mergeAndCount(windowHits);

      final totalApproximateCount = speciesDetected.fold<int>(
        0,
        (sum, s) => sum + s.estimatedCount,
      );

      onProgress?.call(1.0, 'Complete');
      return DetectionResult(
        predictions: topPredictions,
        speciesDetected: speciesDetected,
        noConfidentDetection: speciesDetected.isEmpty,
        totalApproximateCount: totalApproximateCount,
        countNote: speciesDetected.isEmpty
            ? 'No species exceeded ${(confidenceThreshold * 100).round()}% window confidence.'
            : 'Approximate acoustic bout count (15.0 s separation gap).',
        durationSeconds: pcmInfo.durationSeconds,
        sourceName: input.displayName,
        analyzedAt: DateTime.now(),
      );
    } finally {
      try {
        await File(pcmCachePath).delete();
      } catch (_) {}
      if (tempInputFile != null) {
        try {
          await File(tempInputFile!).delete();
        } catch (_) {}
      }
    }
  }

  Future<PcmFileInfo> _decodeToPcmCache(
    AudioInput input, {
    required String pcmCachePath,
    required Directory tempDir,
    required int stamp,
    required void Function(String path) onTempFileCreated,
  }) async {
    final container = detectAudioContainer(
      extension: input.extension,
      header: input.bytes != null && input.bytes!.length >= 12
          ? Uint8List.sublistView(input.bytes!, 0, 12)
          : null,
    );

    if (Platform.isAndroid) {
      final nativeRes = await _nativeDecoder.decodeToPcmFile(
        input,
        outputPath: pcmCachePath,
        targetSampleRate: kTargetSampleRate,
        maxDurationSeconds: kMaxDecodedDurationSeconds,
      );
      return nativeRes.toPcmFileInfo();
    }

    String? sourcePath = input.path;
    if (sourcePath == null && input.bytes != null) {
      final tmp =
          '${tempDir.path}/pakshi_in_$stamp.${input.extension.isEmpty ? "wav" : input.extension}';
      await File(tmp).writeAsBytes(input.bytes!, flush: true);
      onTempFileCreated(tmp);
      sourcePath = tmp;
    }

    if (sourcePath != null && container == AudioContainer.wav) {
      return decodeWavFileToPcmFile(
        sourcePath: sourcePath,
        outputPath: pcmCachePath,
        targetSampleRate: kTargetSampleRate,
        maxDurationSeconds: kMaxDecodedDurationSeconds,
      );
    }

    throw UnsupportedError(
      'Compressed audio decoding requires Android MediaCodec.',
    );
  }

  Future<Float32List> _extractBirdnetEmbedding(Float32List samples144k) async {
    final iso = _isolateInterpreter!;
    final inputTensor = [samples144k.toList(growable: false)];

    final outputs = <int, Object>{};
    for (int i = 0; i < _birdnetOutputShapes.length; i++) {
      final shape = _birdnetOutputShapes[i];
      final cols = shape.isNotEmpty ? shape.last : EmbeddingPooler.embedDim;
      outputs[i] = [List<double>.filled(cols, 0.0)];
    }

    await iso.runForMultipleInputs([inputTensor], outputs);

    final embedOutput = outputs[_birdnetEmbedOutputIdx] as List;
    final rawRow = embedOutput[0];
    if (rawRow is Float32List) {
      return Float32List.fromList(rawRow);
    }
    final listRow = rawRow as List;
    final out = Float32List(listRow.length);
    for (int i = 0; i < listRow.length; i++) {
      out[i] = (listRow[i] as num).toDouble();
    }
    return out;
  }

  Future<Float32List> _runSvm(
    OrtSession session,
    Float32List pooled3072,
  ) async {
    final inputName = session.inputNames.first;
    final inputTensor = await OrtValue.fromList(
      [pooled3072.toList(growable: false)],
      [1, EmbeddingPooler.pooledDim],
    );
    try {
      final outputs = await session.run({inputName: inputTensor});
      try {
        final probValue = outputs.length > 1
            ? outputs.values.elementAt(1)
            : outputs.values.first;
        final rawList = await probValue.asList();
        final probs = rawList.first is List
            ? (rawList.first as List).map((e) => (e as num).toDouble()).toList()
            : rawList.map((e) => (e as num).toDouble()).toList();
        return Float32List.fromList(probs);
      } finally {
        for (final v in outputs.values) {
          await v.dispose();
        }
      }
    } finally {
      await inputTensor.dispose();
    }
  }

  List<Prediction> _topKPredictions(Float32List probs, int k) {
    final count = math.min(probs.length, _idToSpecies.length);
    final indices = List<int>.generate(count, (i) => i);
    indices.sort((a, b) => probs[b].compareTo(probs[a]));
    return indices
        .take(k)
        .map(
          (idx) => Prediction(
            species: _idToSpecies[idx],
            confidence: probs[idx],
          ),
        )
        .toList();
  }

  Future<List<_RawWindowHit>> _runSlidingWindows(
    List<Float32List> normalizedSegments,
  ) async {
    final n = normalizedSegments.length;
    final windowRanges = <(int, int)>[];

    if (n < windowSizeSegments) {
      windowRanges.add((0, n));
    } else {
      for (int start = 0;
          start <= n - windowSizeSegments;
          start += stepSizeSegments) {
        windowRanges.add((start, start + windowSizeSegments));
      }
      if (windowRanges.isNotEmpty && windowRanges.last.$2 < n) {
        windowRanges.add((n - windowSizeSegments, n));
      }
    }

    final hits = <_RawWindowHit>[];
    for (final (startSeg, endSeg) in windowRanges) {
      final slice = normalizedSegments.sublist(startSeg, endSeg);
      final winVec = EmbeddingPooler.poolSegments(slice);
      final probs = await _runSvm(_windowSession!, winVec);

      final top5 = _topKPredictions(probs, topK);
      final startTime = startSeg * segmentSeconds;
      final endTime = endSeg * segmentSeconds;

      for (final pred in top5) {
        if (pred.confidence >= confidenceThreshold) {
          hits.add(
            _RawWindowHit(
              species: pred.species,
              startTime: startTime,
              endTime: endTime,
              confidence: pred.confidence,
              segmentCount: endSeg - startSeg,
            ),
          );
        }
      }
    }
    return hits;
  }

  List<SpeciesDetection> _mergeAndCount(List<_RawWindowHit> hits) {
    if (hits.isEmpty) return const [];

    final bySpecies = <String, List<_RawWindowHit>>{};
    for (final h in hits) {
      bySpecies.putIfAbsent(h.species, () => []).add(h);
    }

    final results = <SpeciesDetection>[];

    bySpecies.forEach((species, rawList) {
      rawList.sort((a, b) => a.startTime.compareTo(b.startTime));

      final mergedEvents = <DetectionEvent>[];
      var curStart = rawList.first.startTime;
      var curEnd = rawList.first.endTime;
      var curMaxConf = rawList.first.confidence;
      var curWindows = 1;

      for (int i = 1; i < rawList.length; i++) {
        final next = rawList[i];
        if (next.startTime - curEnd <= mergeGapSeconds) {
          curEnd = math.max(curEnd, next.endTime);
          curMaxConf = math.max(curMaxConf, next.confidence);
          curWindows += 1;
        } else {
          mergedEvents.add(
            DetectionEvent(
              startTime: curStart,
              endTime: curEnd,
              confidence: curMaxConf,
              segments: curWindows,
            ),
          );
          curStart = next.startTime;
          curEnd = next.endTime;
          curMaxConf = next.confidence;
          curWindows = 1;
        }
      }
      mergedEvents.add(
        DetectionEvent(
          startTime: curStart,
          endTime: curEnd,
          confidence: curMaxConf,
          segments: curWindows,
        ),
      );

      int estimatedCount = 1;
      for (int i = 1; i < mergedEvents.length; i++) {
        if (mergedEvents[i].startTime - mergedEvents[i - 1].endTime >
            occurrenceGapSeconds) {
          estimatedCount += 1;
        }
      }

      final peakSpeciesConf = mergedEvents.fold<double>(
        0.0,
        (best, ev) => math.max(best, ev.confidence),
      );

      results.add(
        SpeciesDetection(
          species: species,
          eventCount: mergedEvents.length,
          estimatedCount: estimatedCount,
          countNote: estimatedCount == 1
              ? '1 acoustic bout detected'
              : '$estimatedCount separate bouts (>15s gap)',
          confidence: peakSpeciesConf,
          events: mergedEvents,
        ),
      );
    });

    results.sort((a, b) => b.confidence.compareTo(a.confidence));
    return results;
  }
}
