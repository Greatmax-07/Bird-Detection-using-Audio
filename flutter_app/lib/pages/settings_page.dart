import 'package:flutter/material.dart';

import '../models/offline_engine_status.dart';
import '../services/history_service.dart';
import '../services/offline_inference_service.dart';
import '../services/theme_service.dart';
import '../widgets/info_banner.dart';
import '../widgets/section_header.dart';

class SettingsPage extends StatefulWidget {
  const SettingsPage({super.key});

  @override
  State<SettingsPage> createState() => _SettingsPageState();
}

class _SettingsPageState extends State<SettingsPage> {
  final OfflineInferenceService _offline = OfflineInferenceService();

  bool _checking = true;
  OfflineEngineStatus? _status;
  String? _error;

  @override
  void initState() {
    super.initState();
    _checkEngine();
  }

  Future<void> _checkEngine() async {
    setState(() {
      _checking = true;
      _error = null;
    });
    try {
      final status = await _offline.checkReadiness();
      if (!mounted) return;
      setState(() {
        _status = status;
        _checking = false;
      });
    } catch (error) {
      if (!mounted) return;
      setState(() {
        _status = null;
        _error = '$error';
        _checking = false;
      });
    }
  }

  Future<void> _confirmClearHistory() async {
    final shouldClear = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('Clear history?'),
        content: const Text(
          'This removes every saved detection from this device.',
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, false),
            child: const Text('Cancel'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(context, true),
            child: const Text('Clear'),
          ),
        ],
      ),
    );
    if (shouldClear == true) {
      await HistoryService.instance.clear();
      if (!mounted) return;
      _showMessage('Detection history cleared.');
    }
  }

  void _showMessage(String message) {
    ScaffoldMessenger.of(context)
        .showSnackBar(SnackBar(content: Text(message)));
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;

    return AnimatedBuilder(
      animation: HistoryService.instance,
      builder: (context, _) {
        final historyCount = HistoryService.instance.entries.length;
        return Scaffold(
          appBar: AppBar(title: const Text('Settings')),
          body: ListView(
            padding: const EdgeInsets.fromLTRB(20, 8, 20, 32),
            children: [
              AnimatedBuilder(
                animation: ThemeService.instance,
                builder: (context, _) {
                  return Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      const SectionHeader(
                        title: 'Appearance',
                        subtitle: 'Choose how BirdEar looks on this device.',
                      ),
                      const SizedBox(height: 10),
                      Card(
                        child: Padding(
                          padding: const EdgeInsets.all(16),
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.stretch,
                            children: [
                              SegmentedButton<ThemeMode>(
                                segments: const [
                                  ButtonSegment(
                                    value: ThemeMode.light,
                                    label: Text('Light'),
                                  ),
                                  ButtonSegment(
                                    value: ThemeMode.dark,
                                    label: Text('Dark'),
                                  ),
                                  ButtonSegment(
                                    value: ThemeMode.system,
                                    label: Text('System'),
                                  ),
                                ],
                                selected: {ThemeService.instance.themeMode},
                                showSelectedIcon: false,
                                onSelectionChanged: (selection) {
                                  ThemeService.instance.setThemeMode(
                                    selection.first,
                                  );
                                },
                              ),
                              const SizedBox(height: 12),
                              Text(
                                'System follows your device appearance setting. '
                                'The choice is saved for the next launch.',
                                style: theme.textTheme.bodySmall?.copyWith(
                                  color: scheme.onSurfaceVariant,
                                  height: 1.4,
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                      const SizedBox(height: 26),
                    ],
                  );
                },
              ),
              const SectionHeader(
                title: 'Offline engine',
                subtitle:
                    'Everything runs on this device. No server is needed.',
              ),
              const SizedBox(height: 10),
              Card(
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
                              Icons.memory_rounded,
                              color: scheme.onPrimaryContainer,
                              size: 21,
                            ),
                          ),
                          const SizedBox(width: 12),
                          Expanded(
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Text(
                                  'BirdEar engine',
                                  style: theme.textTheme.titleMedium?.copyWith(
                                    fontWeight: FontWeight.w800,
                                  ),
                                ),
                                Text(
                                  'BirdNET + regional segment head',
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
                      if (_checking) ...[
                        ClipRRect(
                          borderRadius: BorderRadius.circular(999),
                          child: const LinearProgressIndicator(minHeight: 5),
                        ),
                        const SizedBox(height: 10),
                        Text(
                          'Checking models and mappings...',
                          style: theme.textTheme.bodySmall?.copyWith(
                            color: scheme.onSurfaceVariant,
                          ),
                        ),
                      ] else if (_error != null) ...[
                        InfoBanner(
                          icon: Icons.error_outline_rounded,
                          color: scheme.error,
                          message: _error!,
                        ),
                        const SizedBox(height: 8),
                        TextButton.icon(
                          onPressed: _checkEngine,
                          icon: const Icon(Icons.refresh_rounded),
                          label: const Text('Retry check'),
                        ),
                      ] else if (_status != null) ...[
                        _EngineDetails(status: _status!),
                        const SizedBox(height: 8),
                        TextButton.icon(
                          onPressed: _checkEngine,
                          icon: const Icon(Icons.refresh_rounded),
                          label: const Text('Check again'),
                        ),
                      ],
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 26),
              const SectionHeader(
                title: 'Audio support',
                subtitle: 'Files are decoded and analyzed locally.',
              ),
              const SizedBox(height: 10),
              Card(
                child: Padding(
                  padding: const EdgeInsets.all(18),
                  child: Column(
                    children: const [
                      _AboutRow(
                        icon: Icons.audio_file_rounded,
                        label: 'WAV',
                        value: 'Built-in decoder',
                      ),
                      SizedBox(height: 12),
                      _AboutRow(
                        icon: Icons.music_note_rounded,
                        label: 'MP3 / M4A',
                        value: 'Android media decoder',
                      ),
                      SizedBox(height: 12),
                      _AboutRow(
                        icon: Icons.lock_outline_rounded,
                        label: 'Network',
                        value: 'Not required',
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 12),
              const InfoBanner(
                message: 'Audio never leaves this device. WAV files use the built-in decoder; MP3 and M4A files use the Android media decoder.',
              ),
              const SizedBox(height: 26),
              const SectionHeader(
                title: 'Data',
                subtitle: 'Stored locally on this device.',
              ),
              const SizedBox(height: 10),
              Card(
                child: ListTile(
                  contentPadding: const EdgeInsets.symmetric(
                    horizontal: 18,
                    vertical: 6,
                  ),
                  leading: Container(
                    width: 42,
                    height: 42,
                    decoration: BoxDecoration(
                      color: scheme.primaryContainer,
                      borderRadius: BorderRadius.circular(13),
                    ),
                    child: Icon(
                      Icons.history_rounded,
                      color: scheme.onPrimaryContainer,
                      size: 21,
                    ),
                  ),
                  title: const Text(
                    'Detection history',
                    style: TextStyle(fontWeight: FontWeight.w700),
                  ),
                  subtitle: Text(
                    '$historyCount saved ${historyCount == 1 ? 'detection' : 'detections'}',
                  ),
                  trailing: TextButton(
                    onPressed: historyCount == 0 ? null : _confirmClearHistory,
                    child: const Text('Clear'),
                  ),
                ),
              ),
              const SizedBox(height: 26),
              const SectionHeader(title: 'About BirdEar'),
              const SizedBox(height: 10),
              Card(
                child: Padding(
                  padding: const EdgeInsets.all(18),
                  child: Column(
                    children: const [
                      _AboutRow(
                        icon: Icons.apps_rounded,
                        label: 'Version',
                        value: '1.0.0',
                      ),
                      SizedBox(height: 12),
                      _AboutRow(
                        icon: Icons.location_on_outlined,
                        label: 'Region',
                        value: 'Maharashtra, India',
                      ),
                      SizedBox(height: 12),
                      _AboutRow(
                        icon: Icons.forest_rounded,
                        label: 'Species scope',
                        value: '68 target species',
                      ),
                      SizedBox(height: 12),
                      _AboutRow(
                        icon: Icons.memory_rounded,
                        label: 'Model',
                        value: 'BirdNET + regional segment head',
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 12),
              Text(
                'BirdEar uses BirdNET v2.4 embeddings plus a regional classifier head trained on Maharashtra species. '
                'Counts are separate stretches of calling, not individual birds.',
                style: theme.textTheme.bodySmall?.copyWith(
                  color: scheme.onSurfaceVariant,
                  height: 1.45,
                ),
              ),
            ],
          ),
        );
      },
    );
  }
}

class _EngineDetails extends StatelessWidget {
  const _EngineDetails({required this.status});

  final OfflineEngineStatus status;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final success = theme.brightness == Brightness.dark
        ? const Color(0xFF81C784)
        : const Color(0xFF2E7D32);
    return Container(
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: success.withValues(alpha: 0.1),
        borderRadius: BorderRadius.circular(16),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Icon(Icons.check_circle_rounded, color: success, size: 20),
              const SizedBox(width: 8),
              Text(
                'Ready',
                style: theme.textTheme.titleSmall?.copyWith(
                  fontWeight: FontWeight.w800,
                  color: success,
                ),
              ),
            ],
          ),
          const SizedBox(height: 8),
          Text(
            '${status.classCount} classes · '
            '${status.birdnetMappedClasses} with BirdNET scores',
            style: theme.textTheme.bodySmall?.copyWith(
              color: scheme.onSurfaceVariant,
            ),
          ),
          if (status.params.isNotEmpty) ...[
            const SizedBox(height: 6),
            Text(
              status.params.entries
                  .map((entry) => '${entry.key}: ${_formatValue(entry.value)}')
                  .join('  ·  '),
              style: theme.textTheme.bodySmall?.copyWith(
                color: scheme.onSurfaceVariant,
                height: 1.4,
              ),
            ),
          ],
        ],
      ),
    );
  }

  static String _formatValue(double value) {
    if (value == value.roundToDouble()) return value.toInt().toString();
    return value.toStringAsFixed(2);
  }
}

class _AboutRow extends StatelessWidget {
  const _AboutRow({
    required this.icon,
    required this.label,
    required this.value,
  });

  final IconData icon;
  final String label;
  final String value;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    return Row(
      children: [
        Icon(icon, size: 19, color: scheme.onSurfaceVariant),
        const SizedBox(width: 10),
        SizedBox(
          width: 110,
          child: Text(
            label,
            style: theme.textTheme.bodySmall?.copyWith(
              color: scheme.onSurfaceVariant,
            ),
          ),
        ),
        Expanded(
          child: Text(
            value,
            textAlign: TextAlign.right,
            style: theme.textTheme.bodySmall?.copyWith(
              fontWeight: FontWeight.w600,
            ),
          ),
        ),
      ],
    );
  }
}
