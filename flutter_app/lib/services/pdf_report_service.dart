import 'dart:typed_data';

import 'package:intl/intl.dart';
import 'package:pdf/pdf.dart';
import 'package:pdf/widgets.dart' as pw;

import '../models/detection_result.dart';
import '../models/pdf_report_data.dart';

class PdfReportService {
  PdfReportService._();

  static Future<Uint8List> buildReportPdf(DetectionResult result) async {
    final data = PdfReportData.fromResult(result);
    final doc = pw.Document(
      title: 'Pakshi Acoustic Bird Detection Report',
      author: 'Pakshi Field Guide (Maharashtra)',
    );

    final forestDark = PdfColor.fromHex('#173D2B');
    final forestPrimary = PdfColor.fromHex('#1E4D36');
    final creamBg = PdfColor.fromHex('#F5F3EB');
    final sunGold = PdfColor.fromHex('#F4C44E');
    final borderGrey = PdfColor.fromHex('#D5D0C3');

    final timestampStr = DateFormat('d MMM yyyy, h:mm a').format(data.analyzedAt.toLocal());

    doc.addPage(
      pw.MultiPage(
        pageFormat: PdfPageFormat.a4,
        margin: const pw.EdgeInsets.all(28),
        build: (context) => [
          // Header Banner
          pw.Container(
            padding: const pw.EdgeInsets.all(18),
            decoration: pw.BoxDecoration(
              color: forestPrimary,
              borderRadius: pw.BorderRadius.circular(12),
            ),
            child: pw.Row(
              mainAxisAlignment: pw.MainAxisAlignment.spaceBetween,
              children: [
                pw.Column(
                  crossAxisAlignment: pw.CrossAxisAlignment.start,
                  children: [
                    pw.Text(
                      'Pakshi - Acoustic Bird Detection Report',
                      style: pw.TextStyle(
                        color: PdfColors.white,
                        fontSize: 18,
                        fontWeight: pw.FontWeight.bold,
                      ),
                    ),
                    pw.SizedBox(height: 4),
                    pw.Text(
                      'Maharashtra Avian Bioacoustic Survey (83 Target Species)',
                      style: pw.TextStyle(
                        color: sunGold,
                        fontSize: 11,
                      ),
                    ),
                  ],
                ),
                pw.Text(
                  timestampStr,
                  style: const pw.TextStyle(
                    color: PdfColors.white,
                    fontSize: 10,
                  ),
                ),
              ],
            ),
          ),
          pw.SizedBox(height: 16),

          // Recording Summary Box
          pw.Container(
            padding: const pw.EdgeInsets.all(12),
            decoration: pw.BoxDecoration(
              color: creamBg,
              borderRadius: pw.BorderRadius.circular(8),
              border: pw.Border.all(color: borderGrey),
            ),
            child: pw.Row(
              mainAxisAlignment: pw.MainAxisAlignment.spaceBetween,
              children: [
                _metricCell('Recording', data.recordingName),
                _metricCell('Duration', data.durationText),
                _metricCell('Species Heard', '${data.speciesCount}'),
                _metricCell('Est. Bouts', '${data.totalOccurrences}'),
              ],
            ),
          ),
          pw.SizedBox(height: 18),

          // Detected Species Breakdown (no confidence score column)
          pw.Text(
            'Detected Species & Call Timestamps',
            style: pw.TextStyle(
              fontSize: 14,
              fontWeight: pw.FontWeight.bold,
              color: forestDark,
            ),
          ),
          pw.SizedBox(height: 8),
          if (data.rows.isEmpty)
            pw.Text(
              'No target Maharashtra bird species were detected in this recording.',
              style: const pw.TextStyle(fontSize: 11, color: PdfColors.grey700),
            )
          else
            pw.TableHelper.fromTextArray(
              headerStyle: pw.TextStyle(
                fontWeight: pw.FontWeight.bold,
                color: PdfColors.white,
                fontSize: 10,
              ),
              headerDecoration: pw.BoxDecoration(color: forestPrimary),
              cellStyle: const pw.TextStyle(fontSize: 9.5),
              cellPadding: const pw.EdgeInsets.symmetric(horizontal: 8, vertical: 6),
              headers: const [
                'Species (Common / Scientific)',
                'Bouts',
                'Call Intervals',
              ],
              data: data.rows
                  .map((r) => [
                        '${r.commonName}\n${r.scientificName}',
                        '${r.estimatedOccurrences}',
                        r.intervalsText,
                      ])
                  .toList(),
            ),
          pw.SizedBox(height: 18),

        ],
      ),
    );

    return doc.save();
  }

  static pw.Widget _metricCell(String label, String value) {
    return pw.Column(
      crossAxisAlignment: pw.CrossAxisAlignment.start,
      children: [
        pw.Text(
          label,
          style: const pw.TextStyle(fontSize: 9, color: PdfColors.grey700),
        ),
        pw.SizedBox(height: 2),
        pw.Text(
          value,
          style: pw.TextStyle(fontSize: 11, fontWeight: pw.FontWeight.bold),
        ),
      ],
    );
  }
}
