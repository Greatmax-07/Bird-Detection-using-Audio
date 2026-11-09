import 'dart:convert';
import 'dart:io';

import 'package:birdear/models/detection_result.dart';
import 'package:birdear/models/pdf_report_data.dart';
import 'package:birdear/services/pdf_report_service.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test(
    'low-confidence output is included as candidates with real scores',
    () async {
      final result = _result(
        predictions: const [
          Prediction(species: 'Shikra', confidence: 0.18),
          Prediction(species: 'House Crow', confidence: 0.05),
        ],
      );

      final data = PdfReportData.fromResult(result);
      expect(PdfReportData.heading, 'Identified Sounds / Candidate Species');
      expect(data.entries, hasLength(2));
      expect(data.detectedCount, 0);
      expect(data.candidateCount, 2);
      expect(data.entries.first.species, 'Shikra');
      expect(data.entries.first.confidence, 0.18);
      expect(data.entries.first.detected, isFalse);
      expect(data.entries.last.confidence, 0.05);

      final bytes = await PdfReportService().buildPdf(data, compress: false);
      expect(bytes.length, greaterThan(1000));
      expect(latin1.decode(bytes, allowInvalid: true), startsWith('%PDF'));

      final text = _pdfText(bytes);
      expect(text, contains(PdfReportData.heading));
      expect(text, contains('Shikra'));
      expect(text, contains('Candidate'));
      expect(text, isNot(contains('No bird found')));
      expect(text, isNot(contains('No birds detected')));
      expect(text, isNot(contains('Bird identification failed')));
    },
  );

  test('report includes all identified species without duplicate rows', () {
    final result = _result(
      predictions: const [
        Prediction(species: 'House Crow', confidence: 0.62),
        Prediction(species: 'Shikra', confidence: 0.44),
        Prediction(species: 'Red Vented Bulbul', confidence: 0.31),
        Prediction(species: 'Ashy Drongo', confidence: 0.22),
        Prediction(species: 'Rock Dove', confidence: 0.12),
        Prediction(species: 'Indian Robin', confidence: 0.09),
        Prediction(species: 'Tickells Blue Flycatcher', confidence: 0.04),
      ],
      detections: [
        _detection(
          'House Crow',
          confidence: 0.78,
          events: const [
            DetectionEvent(
              startTime: 3,
              endTime: 9,
              confidence: 0.78,
              segments: 2,
            ),
            DetectionEvent(
              startTime: 15,
              endTime: 18,
              confidence: 0.7,
              segments: 1,
            ),
          ],
        ),
        _detection(
          'Purple Sunbird',
          confidence: 0.35,
          events: const [
            DetectionEvent(
              startTime: 21,
              endTime: 24,
              confidence: 0.35,
              segments: 1,
            ),
          ],
        ),
      ],
    );

    final data = PdfReportData.fromResult(result);
    expect(data.entries, hasLength(8));
    expect(data.entries.map((entry) => entry.species).toSet(), hasLength(8));
    expect(data.detectedCount, 2);
    expect(data.candidateCount, 6);

    final crow = data.entries.firstWhere(
      (entry) => entry.species == 'House Crow',
    );
    expect(crow.detected, isTrue);
    expect(crow.confidence, 0.78);
    expect(crow.eventCount, 2);
    expect(crow.events, hasLength(2));

    final shikra = data.entries.firstWhere(
      (entry) => entry.species == 'Shikra',
    );
    expect(shikra.confidence, 0.44);
    expect(shikra.detected, isFalse);
  });

  test('empty model output keeps a neutral report', () async {
    final result = _result();
    final data = PdfReportData.fromResult(result);
    expect(data.entries, isEmpty);

    final bytes = await PdfReportService().buildPdf(data, compress: false);
    final text = _pdfText(bytes);
    expect(text, contains(PdfReportData.heading));
    expect(text, contains('No candidate species were returned by the model'));
    expect(text, isNot(contains('No bird found')));
    expect(text, isNot(contains('No birds detected')));
    expect(text, isNot(contains('Bird identification failed')));
  });

  test('report file name uses the analyzed timestamp', () {
    expect(
      PdfReportService.fileNameFor(DateTime(2026, 11, 9, 14, 5)),
      'BirdEar_Report_2026-11-09_14-05.pdf',
    );
  });

  test('generated report is stored in the app-managed directory', () async {
    final temp = await Directory.systemTemp.createTemp('birdear_report_');
    addTearDown(() async {
      if (await temp.exists()) {
        await temp.delete(recursive: true);
      }
    });

    final result = _result(
      predictions: const [Prediction(species: 'Shikra', confidence: 0.18)],
    );
    final service = PdfReportService(reportDirectory: () async => temp);
    final report = await service.generateAndStore(result);

    expect(report.fileName, 'BirdEar_Report_2026-11-09_14-05.pdf');
    expect(report.bytes, isNotEmpty);
    final file = File(report.filePath);
    expect(await file.exists(), isTrue);
    expect(await file.readAsBytes(), report.bytes);
  });

  test('large reports span multiple pages', () async {
    final predictions = List<Prediction>.generate(
      40,
      (index) => Prediction(
        species: 'Species ${index.toString().padLeft(2, '0')}',
        confidence: 0.5 - index / 1000,
      ),
    );
    final result = _result(predictions: predictions);
    final data = PdfReportData.fromResult(result);
    final bytes = await PdfReportService().buildPdf(data, compress: false);
    final raw = latin1.decode(bytes, allowInvalid: true);
    final pages = RegExp(r'/Type\s*/Page\b').allMatches(raw).length;
    expect(pages, greaterThanOrEqualTo(2));
    final text = _pdfText(bytes);
    expect(text, contains('Page 1 of $pages'));
    expect(text, contains('Page $pages of $pages'));
  });
}

DetectionResult _result({
  List<Prediction> predictions = const [],
  List<SpeciesDetection> detections = const [],
}) {
  return DetectionResult(
    predictions: predictions,
    speciesDetected: detections,
    noConfidentDetection: detections.isEmpty,
    totalApproximateCount: detections.fold(
      0,
      (sum, detection) => sum + detection.estimatedCount,
    ),
    countNote: 'Counts describe separate stretches of calling.',
    durationSeconds: 30,
    sourceName: 'garden.wav',
    analyzedAt: DateTime(2026, 11, 9, 14, 5),
  );
}

SpeciesDetection _detection(
  String species, {
  required double confidence,
  required List<DetectionEvent> events,
}) {
  return SpeciesDetection(
    species: species,
    eventCount: events.length,
    estimatedCount: events.length,
    countNote: 'Counts describe separate stretches of calling.',
    confidence: confidence,
    events: events,
  );
}

String _pdfText(List<int> bytes) {
  final raw = latin1.decode(bytes, allowInvalid: true);
  final tokens = RegExp(r'\((?:\\.|[^()\\])*\)')
      .allMatches(raw)
      .map((match) => match.group(0)!)
      .map((token) => token.substring(1, token.length - 1))
      .map(
        (token) => token
            .replaceAll(r'\(', '(')
            .replaceAll(r'\)', ')')
            .replaceAll(r'\\', r'\'),
      );
  return tokens.join(' ');
}
