import 'package:flutter/material.dart';

import '../models/detection_result.dart';
import '../pages/pdf_preview_page.dart';
import '../theme/app_theme.dart';

class PdfReportCard extends StatelessWidget {
  const PdfReportCard({super.key, required this.result});

  final DetectionResult result;

  @override
  Widget build(BuildContext context) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Row(
          children: [
            Container(
              width: 44,
              height: 44,
              decoration: BoxDecoration(
                color: PakshiColors.matchHighBg,
                borderRadius: BorderRadius.circular(12),
              ),
              child: const Icon(
                Icons.picture_as_pdf_rounded,
                color: PakshiColors.forestPrimary,
              ),
            ),
            const SizedBox(width: 14),
            const Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Export Acoustic Report',
                    style: TextStyle(
                      fontSize: 15,
                      fontWeight: FontWeight.w700,
                      color: PakshiColors.textPrimary,
                    ),
                  ),
                  SizedBox(height: 2),
                  Text(
                    'Generate & share an A4 PDF summary',
                    style: TextStyle(
                      fontSize: 12.5,
                      color: PakshiColors.textSecondary,
                    ),
                  ),
                ],
              ),
            ),
            FilledButton(
              onPressed: () {
                Navigator.of(context).push(
                  MaterialPageRoute(
                    builder: (_) => PdfPreviewPage(result: result),
                  ),
                );
              },
              child: const Text('PDF'),
            ),
          ],
        ),
      ),
    );
  }
}
