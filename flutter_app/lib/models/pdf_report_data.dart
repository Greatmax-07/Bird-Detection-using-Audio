import '../services/bird_catalog_service.dart';
import '../utils/formatters.dart';
import 'detection_result.dart';

class PdfSpeciesRow {
  const PdfSpeciesRow({
    required this.commonName,
    required this.scientificName,
    required this.marathiLabel,
    required this.confidencePct,
    required this.eventCount,
    required this.estimatedOccurrences,
    required this.intervalsText,
  });

  final String commonName;
  final String scientificName;
  final String marathiLabel;
  final int confidencePct;
  final int eventCount;
  final int estimatedOccurrences;
  final String intervalsText;
}

class PdfReportData {
  const PdfReportData({
    required this.recordingName,
    required this.analyzedAt,
    required this.durationText,
    required this.speciesCount,
    required this.totalOccurrences,
    required this.rows,
    required this.topPredictions,
  });

  final String recordingName;
  final DateTime analyzedAt;
  final String durationText;
  final int speciesCount;
  final int totalOccurrences;
  final List<PdfSpeciesRow> rows;
  final List<Prediction> topPredictions;

  factory PdfReportData.fromResult(DetectionResult result) {
    final rows = result.speciesDetected.map((sp) {
      final info = BirdCatalogService.instance.lookup(sp.species);
      final intervals = sp.events
          .map((e) => '${formatClock(e.startTime)}-${formatClock(e.endTime)}')
          .join(', ');
      return PdfSpeciesRow(
        commonName: info.commonName,
        scientificName: info.scientificName,
        marathiLabel: '${info.marathiName} (${info.marathiRoman})',
        confidencePct: (sp.confidence * 100).round(),
        eventCount: sp.eventCount,
        estimatedOccurrences: sp.estimatedCount,
        intervalsText: intervals.isEmpty ? 'Full recording' : intervals,
      );
    }).toList();

    return PdfReportData(
      recordingName: result.sourceName,
      analyzedAt: result.analyzedAt,
      durationText: formatClock(result.durationSeconds),
      speciesCount: result.speciesDetected.length,
      totalOccurrences: result.totalApproximateCount,
      rows: rows,
      topPredictions: result.predictions.take(5).toList(),
    );
  }
}
