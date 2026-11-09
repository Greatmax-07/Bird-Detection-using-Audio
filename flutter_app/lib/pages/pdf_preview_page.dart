import 'package:flutter/material.dart';
import 'package:printing/printing.dart';

import '../services/pdf_report_service.dart';

class PdfPreviewPage extends StatelessWidget {
  const PdfPreviewPage({super.key, required this.report});

  final GeneratedPdfReport report;

  Future<void> _share(BuildContext context) async {
    try {
      await PdfReportService.share(report);
    } catch (error) {
      if (!context.mounted) return;
      _showMessage(context, 'Could not share the report: $error');
    }
  }

  Future<void> _save(BuildContext context) async {
    try {
      final saved = await PdfReportService.saveAs(report);
      if (!context.mounted || !saved) return;
      _showMessage(context, 'Report saved.');
    } catch (error) {
      if (!context.mounted) return;
      _showMessage(context, 'Could not save the report: $error');
    }
  }

  void _showMessage(BuildContext context, String message) {
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(SnackBar(content: Text(message)));
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('PDF report')),
      body: PdfPreview(
        build: (format) async => report.bytes,
        pdfFileName: report.fileName,
        allowPrinting: false,
        allowSharing: false,
        canChangePageFormat: false,
        canChangeOrientation: false,
        canDebug: false,
        useActions: true,
        actions: [
          IconButton(
            tooltip: 'Share report',
            onPressed: () => _share(context),
            icon: const Icon(Icons.share_rounded),
          ),
          IconButton(
            tooltip: 'Save report',
            onPressed: () => _save(context),
            icon: const Icon(Icons.download_rounded),
          ),
        ],
      ),
    );
  }
}
