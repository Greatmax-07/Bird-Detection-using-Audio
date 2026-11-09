import 'package:flutter/material.dart';

import '../models/detection_result.dart';
import '../pages/pdf_preview_page.dart';
import '../services/pdf_report_service.dart';

class PdfReportCard extends StatefulWidget {
  const PdfReportCard({super.key, required this.result});

  final DetectionResult result;

  @override
  State<PdfReportCard> createState() => _PdfReportCardState();
}

class _PdfReportCardState extends State<PdfReportCard> {
  final PdfReportService _service = PdfReportService();

  GeneratedPdfReport? _report;
  String? _error;
  bool _generating = true;
  bool _working = false;

  @override
  void initState() {
    super.initState();
    _generate();
  }

  @override
  void didUpdateWidget(covariant PdfReportCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (!identical(oldWidget.result, widget.result)) {
      _generate();
    }
  }

  Future<void> _generate() async {
    setState(() {
      _generating = true;
      _error = null;
      _report = null;
    });
    try {
      final report = await _service.generateAndStore(widget.result);
      if (!mounted) return;
      setState(() {
        _report = report;
        _generating = false;
      });
    } catch (error) {
      if (!mounted) return;
      setState(() {
        _error = '$error';
        _generating = false;
      });
    }
  }

  Future<void> _share() async {
    final report = _report;
    if (report == null || _working) return;
    setState(() => _working = true);
    try {
      await PdfReportService.share(report);
    } catch (error) {
      if (mounted) _showMessage('Could not share the report: $error');
    } finally {
      if (mounted) setState(() => _working = false);
    }
  }

  Future<void> _save() async {
    final report = _report;
    if (report == null || _working) return;
    setState(() => _working = true);
    try {
      final saved = await PdfReportService.saveAs(report);
      if (saved && mounted) _showMessage('Report saved.');
    } catch (error) {
      if (mounted) _showMessage('Could not save the report: $error');
    } finally {
      if (mounted) setState(() => _working = false);
    }
  }

  void _view() {
    final report = _report;
    if (report == null) return;
    Navigator.of(
      context,
    ).push(MaterialPageRoute(builder: (_) => PdfPreviewPage(report: report)));
  }

  void _showMessage(String message) {
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(SnackBar(content: Text(message)));
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(18),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Container(
                  width: 42,
                  height: 42,
                  decoration: BoxDecoration(
                    color: scheme.primaryContainer,
                    borderRadius: BorderRadius.circular(13),
                  ),
                  child: Icon(
                    Icons.picture_as_pdf_rounded,
                    color: scheme.onPrimaryContainer,
                    size: 22,
                  ),
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        'PDF report',
                        style: theme.textTheme.titleMedium?.copyWith(
                          fontWeight: FontWeight.w800,
                        ),
                      ),
                      Text(
                        _generating
                            ? 'Preparing on this device...'
                            : _report?.fileName ?? 'Report unavailable',
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: theme.textTheme.bodySmall?.copyWith(
                          color: scheme.onSurfaceVariant,
                        ),
                      ),
                    ],
                  ),
                ),
              ],
            ),
            const SizedBox(height: 14),
            if (_generating) ...[
              ClipRRect(
                borderRadius: BorderRadius.circular(999),
                child: const LinearProgressIndicator(minHeight: 5),
              ),
              const SizedBox(height: 10),
              Text(
                'Building the report from the stored analysis result.',
                style: theme.textTheme.bodySmall?.copyWith(
                  color: scheme.onSurfaceVariant,
                ),
              ),
            ] else if (_error != null) ...[
              Text(
                'The analysis finished, but the PDF could not be created.',
                style: theme.textTheme.bodySmall?.copyWith(
                  color: scheme.error,
                  height: 1.4,
                ),
              ),
              const SizedBox(height: 8),
              TextButton.icon(
                onPressed: _generate,
                icon: const Icon(Icons.refresh_rounded),
                label: const Text('Try PDF again'),
              ),
            ] else
              Wrap(
                spacing: 8,
                runSpacing: 8,
                children: [
                  FilledButton.tonalIcon(
                    onPressed: _working ? null : _view,
                    icon: const Icon(Icons.visibility_rounded),
                    label: const Text('View'),
                  ),
                  OutlinedButton.icon(
                    onPressed: _working ? null : _share,
                    icon: const Icon(Icons.share_rounded),
                    label: const Text('Share'),
                  ),
                  OutlinedButton.icon(
                    onPressed: _working ? null : _save,
                    icon: const Icon(Icons.download_rounded),
                    label: const Text('Save'),
                  ),
                ],
              ),
          ],
        ),
      ),
    );
  }
}
