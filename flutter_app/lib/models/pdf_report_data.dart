import 'detection_result.dart';

class PdfReportEntry {
  const PdfReportEntry({
    required this.species,
    required this.confidence,
    required this.detected,
    required this.eventCount,
    required this.events,
  });

  final String species;
  final double confidence;
  final bool detected;
  final int eventCount;
  final List<DetectionEvent> events;

  String get resultLabel => detected ? 'Detection' : 'Candidate';

  String get displaySpecies => species.replaceAll('_', ' ');
}

class PdfReportData {
  const PdfReportData({
    required this.sourceName,
    required this.analyzedAt,
    required this.durationSeconds,
    required this.entries,
  });

  static const String heading = 'Identified Sounds / Candidate Species';

  final String sourceName;
  final DateTime analyzedAt;
  final double durationSeconds;
  final List<PdfReportEntry> entries;

  int get detectedCount => entries.where((entry) => entry.detected).length;
  int get candidateCount => entries.where((entry) => !entry.detected).length;

  factory PdfReportData.fromResult(DetectionResult result) {
    final entries = <String, PdfReportEntry>{};

    for (final prediction in result.predictions) {
      if (!prediction.confidence.isFinite || prediction.confidence <= 0) {
        continue;
      }
      entries[prediction.species] = PdfReportEntry(
        species: prediction.species,
        confidence: prediction.confidence,
        detected: false,
        eventCount: 0,
        events: const [],
      );
    }

    for (final detection in result.speciesDetected) {
      final events = [...detection.events]
        ..sort((a, b) => a.startTime.compareTo(b.startTime));
      entries[detection.species] = PdfReportEntry(
        species: detection.species,
        confidence: detection.confidence,
        detected: true,
        eventCount: detection.eventCount > 0
            ? detection.eventCount
            : events.length,
        events: events,
      );
    }

    final sorted = entries.values.toList()
      ..sort((a, b) {
        final byConfidence = b.confidence.compareTo(a.confidence);
        if (byConfidence != 0) return byConfidence;
        return a.species.compareTo(b.species);
      });

    return PdfReportData(
      sourceName: result.sourceName,
      analyzedAt: result.analyzedAt,
      durationSeconds: result.durationSeconds,
      entries: sorted,
    );
  }
}
