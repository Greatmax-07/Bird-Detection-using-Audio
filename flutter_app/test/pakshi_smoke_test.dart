import 'package:birdear/models/detection_result.dart';
import 'package:birdear/services/bird_catalog_service.dart';
import 'package:birdear/services/pdf_report_service.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('Loads all 83 Maharashtra species with Marathi names and builds A4 PDF', () async {
    await BirdCatalogService.instance.ensureLoaded();
    expect(BirdCatalogService.instance.all.length, 83);

    final crow = BirdCatalogService.instance.lookup('House_Crow');
    expect(crow.commonName, 'House Crow');
    expect(crow.scientificName, 'Corvus splendens');
    expect(crow.marathiName, 'कावळा');

    final parakeet = BirdCatalogService.instance.lookup('Rose-ringed_Parakeet');
    expect(parakeet.marathiName, 'पोपट');

    final sampleResult = DetectionResult(
      predictions: const [
        Prediction(species: 'Indian_Peafowl', confidence: 0.94),
      ],
      speciesDetected: const [
        SpeciesDetection(
          species: 'Indian_Peafowl',
          eventCount: 1,
          estimatedCount: 1,
          countNote: '1 acoustic bout detected',
          confidence: 0.94,
          events: [
            DetectionEvent(
              startTime: 0.0,
              endTime: 15.0,
              confidence: 0.94,
              segments: 5,
            ),
          ],
        ),
      ],
      noConfidentDetection: false,
      totalApproximateCount: 1,
      countNote: '1 acoustic bout detected',
      durationSeconds: 18.0,
      sourceName: 'Indian_peafowl2.mp3',
      analyzedAt: DateTime(2026, 12, 16, 15, 0),
    );

    final pdfBytes = await PdfReportService.buildReportPdf(sampleResult);
    expect(pdfBytes.length, greaterThan(1000));
  });
}
