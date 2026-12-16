import 'package:flutter/material.dart';
import 'package:printing/printing.dart';

import '../models/detection_result.dart';
import '../services/pdf_report_service.dart';

class PdfPreviewPage extends StatelessWidget {
  const PdfPreviewPage({super.key, required this.result});

  final DetectionResult result;

  @override
  Widget build(BuildContext context) {
    final safeBase = result.sourceName.replaceAll(RegExp(r'[^a-zA-Z0-9_-]'), '_');
    return Scaffold(
      appBar: AppBar(
        title: const Text('Pakshi PDF Report'),
      ),
      body: PdfPreview(
        pdfFileName: 'Pakshi_Report_$safeBase.pdf',
        canChangePageFormat: false,
        canChangeOrientation: false,
        build: (_) => PdfReportService.buildReportPdf(result),
      ),
    );
  }
}
