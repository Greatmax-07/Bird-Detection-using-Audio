import 'dart:io';
import 'dart:typed_data';

import 'package:file_picker/file_picker.dart';
import 'package:intl/intl.dart';
import 'package:path_provider/path_provider.dart';
import 'package:pdf/pdf.dart';
import 'package:pdf/widgets.dart' as pw;
import 'package:printing/printing.dart';

import '../models/detection_result.dart';
import '../models/pdf_report_data.dart';
import '../utils/formatters.dart';

typedef PdfReportDirectoryProvider = Future<Directory> Function();

class GeneratedPdfReport {
  const GeneratedPdfReport({
    required this.fileName,
    required this.bytes,
    required this.filePath,
  });

  final String fileName;
  final Uint8List bytes;
  final String filePath;
}

class PdfReportService {
  PdfReportService({PdfReportDirectoryProvider? reportDirectory})
    : _reportDirectory = reportDirectory ?? _defaultReportDirectory;

  final PdfReportDirectoryProvider _reportDirectory;

  static const String _folderName = 'BirdEar Reports';

  static Future<Directory> _defaultReportDirectory() async {
    final documents = await getApplicationDocumentsDirectory();
    return Directory('${documents.path}${Platform.pathSeparator}$_folderName');
  }

  static String fileNameFor(DateTime analyzedAt) {
    final stamp = DateFormat('yyyy-MM-dd_HH-mm').format(analyzedAt.toLocal());
    return 'BirdEar_Report_$stamp.pdf';
  }

  Future<GeneratedPdfReport> generateAndStore(DetectionResult result) async {
    final data = PdfReportData.fromResult(result);
    final bytes = await buildPdf(data);
    final directory = await _reportDirectory();
    if (!await directory.exists()) {
      await directory.create(recursive: true);
    }
    final fileName = fileNameFor(result.analyzedAt);
    final file = File('${directory.path}${Platform.pathSeparator}$fileName');
    await file.writeAsBytes(bytes, flush: true);
    return GeneratedPdfReport(
      fileName: fileName,
      bytes: bytes,
      filePath: file.path,
    );
  }

  Future<Uint8List> buildPdf(PdfReportData data, {bool compress = true}) async {
    final document = pw.Document(
      title: 'BirdEar report - ${data.sourceName}',
      author: 'BirdEar',
      subject: 'On-device bird sound identification report',
      creator: 'BirdEar',
      compress: compress,
    );

    document.addPage(
      pw.MultiPage(
        pageFormat: PdfPageFormat.a4,
        margin: const pw.EdgeInsets.fromLTRB(36, 36, 36, 32),
        footer: _footer,
        build: (context) => [
          _header(data),
          pw.SizedBox(height: 18),
          _recordingDetails(data),
          pw.SizedBox(height: 22),
          pw.Text(
            PdfReportData.heading,
            style: pw.TextStyle(
              fontSize: 15,
              fontWeight: pw.FontWeight.bold,
              color: _ink,
            ),
          ),
          pw.SizedBox(height: 5),
          pw.Text(
            data.entries.isEmpty
                ? 'No candidate species were returned by the model for this recording.'
                : '${data.entries.length} species listed - '
                      '${data.detectedCount} detection'
                      '${data.detectedCount == 1 ? '' : 's'}, '
                      '${data.candidateCount} candidate'
                      '${data.candidateCount == 1 ? '' : 's'}.',
            style: pw.TextStyle(fontSize: 10, color: _muted, lineSpacing: 2),
          ),
          pw.SizedBox(height: 12),
          if (data.entries.isEmpty)
            _emptyReport()
          else ...[
            _speciesTable(data.entries),
            pw.SizedBox(height: 14),
            pw.Container(
              padding: const pw.EdgeInsets.all(12),
              decoration: pw.BoxDecoration(
                color: _soft,
                borderRadius: pw.BorderRadius.circular(8),
              ),
              child: pw.Text(
                'Detections met the configured confidence threshold. '
                'Candidates are lower-confidence matches and are shown for '
                'completeness without being treated as confirmed. '
                'Counts describe separate stretches of calling, not individual birds.',
                style: pw.TextStyle(fontSize: 9, color: _muted, lineSpacing: 2),
              ),
            ),
          ],
          pw.SizedBox(height: 22),
          pw.Text(
            'About this report',
            style: pw.TextStyle(
              fontSize: 12,
              fontWeight: pw.FontWeight.bold,
              color: _ink,
            ),
          ),
          pw.SizedBox(height: 6),
          pw.Text(
            'This report was generated on this device from the stored BirdEar '
            'analysis result. Confidence values are shown exactly as produced '
            'by the model; they have not been normalized or adjusted for the '
            'report.',
            style: pw.TextStyle(fontSize: 9, color: _muted, lineSpacing: 2),
          ),
        ],
      ),
    );

    return document.save();
  }

  static Future<bool> saveAs(GeneratedPdfReport report) async {
    final location = await FilePicker.saveFile(
      dialogTitle: 'Save BirdEar report',
      fileName: report.fileName,
      bytes: report.bytes,
      mimeType: 'application/pdf',
    );
    return location != null;
  }

  static Future<void> share(GeneratedPdfReport report) {
    return Printing.sharePdf(
      bytes: report.bytes,
      filename: report.fileName,
      subject: 'BirdEar report - ${report.fileName}',
    );
  }

  static pw.Widget _header(PdfReportData data) {
    return pw.Container(
      padding: const pw.EdgeInsets.all(18),
      decoration: pw.BoxDecoration(
        color: _brand,
        borderRadius: pw.BorderRadius.circular(12),
      ),
      child: pw.Row(
        crossAxisAlignment: pw.CrossAxisAlignment.start,
        children: [
          pw.Expanded(
            child: pw.Column(
              crossAxisAlignment: pw.CrossAxisAlignment.start,
              children: [
                pw.Text(
                  'BirdEar',
                  style: pw.TextStyle(
                    color: PdfColors.white,
                    fontSize: 24,
                    fontWeight: pw.FontWeight.bold,
                  ),
                ),
                pw.SizedBox(height: 4),
                pw.Text(
                  'Bird sound identification report',
                  style: const pw.TextStyle(
                    color: PdfColors.white,
                    fontSize: 11,
                  ),
                ),
              ],
            ),
          ),
          pw.Column(
            crossAxisAlignment: pw.CrossAxisAlignment.end,
            children: [
              pw.Text(
                DateFormat('d MMM yyyy').format(data.analyzedAt.toLocal()),
                style: pw.TextStyle(
                  color: PdfColors.white,
                  fontSize: 11,
                  fontWeight: pw.FontWeight.bold,
                ),
              ),
              pw.SizedBox(height: 3),
              pw.Text(
                DateFormat('h:mm a').format(data.analyzedAt.toLocal()),
                style: const pw.TextStyle(color: PdfColors.white, fontSize: 10),
              ),
            ],
          ),
        ],
      ),
    );
  }

  static pw.Widget _recordingDetails(PdfReportData data) {
    return pw.Container(
      padding: const pw.EdgeInsets.all(14),
      decoration: pw.BoxDecoration(
        border: pw.Border.all(color: _border, width: 0.8),
        borderRadius: pw.BorderRadius.circular(10),
      ),
      child: pw.Column(
        children: [
          _detailRow('Recording', data.sourceName),
          pw.SizedBox(height: 7),
          _detailRow('Analyzed', formatTimestamp(data.analyzedAt)),
          pw.SizedBox(height: 7),
          _detailRow('Length', formatDuration(data.durationSeconds)),
          pw.SizedBox(height: 7),
          _detailRow('Report file', fileNameFor(data.analyzedAt)),
        ],
      ),
    );
  }

  static pw.Widget _detailRow(String label, String value) {
    return pw.Row(
      crossAxisAlignment: pw.CrossAxisAlignment.start,
      children: [
        pw.SizedBox(
          width: 82,
          child: pw.Text(
            label,
            style: pw.TextStyle(
              fontSize: 9,
              color: _muted,
              fontWeight: pw.FontWeight.bold,
            ),
          ),
        ),
        pw.Expanded(
          child: pw.Text(
            value,
            style: pw.TextStyle(fontSize: 9, color: _ink, lineSpacing: 2),
          ),
        ),
      ],
    );
  }

  static pw.Widget _emptyReport() {
    return pw.Container(
      width: double.infinity,
      padding: const pw.EdgeInsets.all(16),
      decoration: pw.BoxDecoration(
        color: _soft,
        borderRadius: pw.BorderRadius.circular(8),
      ),
      child: pw.Text(
        'The model did not return any species above zero confidence for this '
        'recording. This report reflects the model output only.',
        style: pw.TextStyle(fontSize: 10, color: _muted, lineSpacing: 2),
      ),
    );
  }

  static pw.Widget _speciesTable(List<PdfReportEntry> entries) {
    return pw.Table(
      border: pw.TableBorder(
        horizontalInside: pw.BorderSide(color: _border, width: 0.6),
        bottom: pw.BorderSide(color: _border, width: 0.6),
      ),
      columnWidths: {
        0: const pw.FlexColumnWidth(4.2),
        1: const pw.FlexColumnWidth(1.35),
        2: const pw.FlexColumnWidth(1.55),
        3: const pw.FlexColumnWidth(4.0),
      },
      children: [
        pw.TableRow(
          repeat: true,
          decoration: pw.BoxDecoration(color: _soft),
          children: [
            _headerCell('Species'),
            _headerCell('Confidence', align: pw.TextAlign.right),
            _headerCell('Result'),
            _headerCell('Call timing'),
          ],
        ),
        for (var index = 0; index < entries.length; index++)
          pw.TableRow(
            decoration: pw.BoxDecoration(
              color: index.isEven ? PdfColors.white : _stripe,
            ),
            children: [
              _bodyCell(entries[index].displaySpecies, bold: true),
              _bodyCell(
                formatPercent(entries[index].confidence),
                align: pw.TextAlign.right,
                color: entries[index].detected ? _detection : _candidate,
                bold: true,
              ),
              _bodyCell(
                entries[index].resultLabel,
                color: entries[index].detected ? _detection : _candidate,
              ),
              _bodyCell(_timingSummary(entries[index])),
            ],
          ),
      ],
    );
  }

  static String _timingSummary(PdfReportEntry entry) {
    if (entry.events.isEmpty) return '-';
    final eventCount = entry.eventCount > 0
        ? entry.eventCount
        : entry.events.length;
    final shown = entry.events
        .take(6)
        .map((event) {
          return '${formatClock(event.startTime)}-${formatClock(event.endTime)}';
        })
        .join(', ');
    final extra = entry.events.length > 6
        ? ', +${entry.events.length - 6} more'
        : '';
    return '$eventCount event${eventCount == 1 ? '' : 's'}: $shown$extra';
  }

  static pw.Widget _headerCell(String text, {pw.TextAlign? align}) {
    return pw.Padding(
      padding: const pw.EdgeInsets.symmetric(horizontal: 6, vertical: 7),
      child: pw.Text(
        text,
        textAlign: align,
        style: pw.TextStyle(
          fontSize: 8.5,
          color: _ink,
          fontWeight: pw.FontWeight.bold,
        ),
      ),
    );
  }

  static pw.Widget _bodyCell(
    String text, {
    bool bold = false,
    pw.TextAlign? align,
    PdfColor? color,
  }) {
    return pw.Padding(
      padding: const pw.EdgeInsets.symmetric(horizontal: 6, vertical: 7),
      child: pw.Text(
        text,
        textAlign: align,
        style: pw.TextStyle(
          fontSize: 8.5,
          color: color ?? _ink,
          fontWeight: bold ? pw.FontWeight.bold : pw.FontWeight.normal,
          lineSpacing: 1.5,
        ),
      ),
    );
  }

  static pw.Widget _footer(pw.Context context) {
    return pw.Container(
      margin: const pw.EdgeInsets.only(top: 12),
      child: pw.Row(
        mainAxisAlignment: pw.MainAxisAlignment.spaceBetween,
        children: [
          pw.Text(
            'BirdEar - generated on this device',
            style: pw.TextStyle(fontSize: 8, color: _muted),
          ),
          pw.Text(
            'Page ${context.pageNumber} of ${context.pagesCount}',
            style: pw.TextStyle(fontSize: 8, color: _muted),
          ),
        ],
      ),
    );
  }

  static final PdfColor _brand = PdfColor.fromHex('#2E7D5B');
  static final PdfColor _ink = PdfColor.fromHex('#1F2A24');
  static final PdfColor _muted = PdfColor.fromHex('#5C6B63');
  static final PdfColor _border = PdfColor.fromHex('#D7E2DB');
  static final PdfColor _soft = PdfColor.fromHex('#EDF5F0');
  static final PdfColor _stripe = PdfColor.fromHex('#F8FBF9');
  static final PdfColor _detection = PdfColor.fromHex('#2E7D32');
  static final PdfColor _candidate = PdfColor.fromHex('#8A5A00');
}
