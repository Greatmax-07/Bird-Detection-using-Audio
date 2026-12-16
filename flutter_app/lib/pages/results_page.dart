import 'package:flutter/material.dart';

import '../models/audio_input.dart';
import '../models/detection_result.dart';
import '../services/bird_catalog_service.dart';
import '../services/history_service.dart';
import '../services/offline_svm_service.dart';
import '../theme/app_theme.dart';
import '../widgets/audio_player_card.dart';
import '../widgets/error_view.dart';
import '../widgets/pakshi_header.dart';
import '../widgets/pakshi_species_card.dart';
import '../widgets/pdf_report_card.dart';
import '../widgets/soundscape_card.dart';
import 'species_detail_page.dart';

class ResultsPage extends StatefulWidget {
  const ResultsPage.analyze({super.key, required this.input})
    : initialResult = null;

  const ResultsPage.fromResult({super.key, required this.initialResult})
    : input = null;

  final AudioInput? input;
  final DetectionResult? initialResult;

  @override
  State<ResultsPage> createState() => _ResultsPageState();
}

class _ResultsPageState extends State<ResultsPage> {
  final GlobalKey<AudioPlayerCardState> _playerKey = GlobalKey();

  DetectionResult? _result;
  String? _error;
  bool _loading = false;
  bool _saved = false;

  @override
  void initState() {
    super.initState();
    _result = widget.initialResult;
    if (_result != null) {
      _saved = true;
    } else {
      _run();
    }
  }

  Future<void> _run() async {
    final input = widget.input;
    if (input == null) return;
    setState(() {
      _loading = true;
      _error = null;
      _result = null;
    });
    try {
      await BirdCatalogService.instance.ensureLoaded();
      final result = await OfflineSvmService.instance.predict(input);
      if (!mounted) return;
      setState(() {
        _result = result;
        _loading = false;
      });
      if (!_saved) {
        _saved = true;
        await HistoryService.instance.add(result);
      }
    } catch (error) {
      if (!mounted) return;
      setState(() {
        _loading = false;
        _error = 'Could not analyze this recording: $error';
      });
    }
  }

  void _playClip(double startSeconds, double endSeconds) {
    _playerKey.currentState?.playInterval(startSeconds, endSeconds);
  }

  @override
  Widget build(BuildContext context) {
    final canRetry = widget.input != null;
    final speciesCount = _result?.speciesDetected.length ?? 0;
    final headerSubtitle = _loading
        ? 'Listening to your recording...'
        : (_error != null
            ? 'Analysis interrupted'
            : (speciesCount == 0
                ? 'No birds heard in your recording'
                : '$speciesCount ${speciesCount == 1 ? 'bird' : 'birds'} heard in your recording'));

    return Scaffold(
      backgroundColor: PakshiColors.creamBg,
      body: Column(
        children: [
          PakshiResultsHeader(
            subtitle: headerSubtitle,
            onBack: () => Navigator.of(context).pop(),
            trailing: (canRetry && !_loading)
                ? IconButton(
                    onPressed: _run,
                    tooltip: 'Analyze again',
                    icon: const Icon(Icons.refresh_rounded, color: Colors.white),
                  )
                : null,
          ),
          Expanded(child: _buildBody(canRetry)),
        ],
      ),
    );
  }

  Widget _buildBody(bool canRetry) {
    if (_loading) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(32),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              const SizedBox(
                width: 64,
                height: 64,
                child: CircularProgressIndicator(
                  strokeWidth: 3.5,
                  color: PakshiColors.forestPrimary,
                ),
              ),
              const SizedBox(height: 22),
              Text(
                'Listening for birds...',
                style: AppTheme.serifTitle(fontSize: 24),
              ),
              const SizedBox(height: 8),
              Text(
                widget.input?.displayName ?? 'Audio clip',
                textAlign: TextAlign.center,
                style: const TextStyle(
                  color: PakshiColors.textSecondary,
                  fontSize: 14,
                ),
              ),
            ],
          ),
        ),
      );
    }

    if (_error != null) {
      return ErrorView(
        title: 'Could not analyze audio',
        message: _error!,
        onRetry: canRetry ? _run : null,
      );
    }

    final result = _result;
    if (result == null) {
      return const ErrorView(message: 'No analysis result is available.');
    }

    final playbackInput = widget.input;
    final species = result.speciesDetected;

    return ListView(
      padding: const EdgeInsets.fromLTRB(18, 16, 18, 32),
      children: [
        if (playbackInput != null && playbackInput.hasData) ...[
          AudioPlayerCard(
            key: _playerKey,
            input: playbackInput,
            result: result,
          ),
          const SizedBox(height: 14),
        ],
        SoundscapeCard(result: result),
        const SizedBox(height: 16),
        if (species.isEmpty)
          Card(
            child: Padding(
              padding: const EdgeInsets.all(22),
              child: Column(
                children: [
                  const Icon(
                    Icons.search_off_rounded,
                    size: 36,
                    color: PakshiColors.textSecondary,
                  ),
                  const SizedBox(height: 12),
                  Text(
                    'No confident bird detected',
                    style: AppTheme.serifTitle(fontSize: 20),
                  ),
                  const SizedBox(height: 6),
                  const Text(
                    'Try recording closer to the bird or uploading a clearer clip.',
                    textAlign: TextAlign.center,
                    style: TextStyle(color: PakshiColors.textSecondary),
                  ),
                ],
              ),
            ),
          )
        else
          for (final sp in species)
            Padding(
              padding: const EdgeInsets.only(bottom: 14),
              child: PakshiSpeciesCard(
                species: sp,
                onPlayInterval: (playbackInput != null && playbackInput.hasData)
                    ? _playClip
                    : null,
                onOpenDetail: () {
                  final info = BirdCatalogService.instance.lookup(sp.species);
                  Navigator.of(context).push(
                    MaterialPageRoute(
                      builder: (_) => SpeciesDetailPage(
                        info: info,
                        detection: sp,
                        onPlayInterval:
                            (playbackInput != null && playbackInput.hasData)
                                ? _playClip
                                : null,
                      ),
                    ),
                  );
                },
              ),
            ),
        const SizedBox(height: 6),
        PdfReportCard(result: result),
      ],
    );
  }
}
