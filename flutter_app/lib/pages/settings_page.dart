import 'package:flutter/material.dart';

import '../services/history_service.dart';
import '../services/offline_svm_service.dart';
import '../widgets/info_banner.dart';
import '../widgets/section_header.dart';

class SettingsPage extends StatefulWidget {
  const SettingsPage({super.key});

  @override
  State<SettingsPage> createState() => _SettingsPageState();
}

class _SettingsPageState extends State<SettingsPage> {
  bool _checking = false;
  OfflineEngineInfo? _engineInfo;

  @override
  void initState() {
    super.initState();
    _verifyModels();
  }

  Future<void> _verifyModels() async {
    setState(() => _checking = true);
    final info = await OfflineSvmService.instance.status();
    if (!mounted) return;
    setState(() {
      _engineInfo = info;
      _checking = false;
    });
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
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Detection history cleared.')),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final classCount = _engineInfo?.numClasses ?? OfflineSvmService.numClasses;

    return AnimatedBuilder(
      animation: HistoryService.instance,
      builder: (context, _) {
        final historyCount = HistoryService.instance.entries.length;
        return Scaffold(
          appBar: AppBar(title: const Text('Settings')),
          body: ListView(
            padding: const EdgeInsets.fromLTRB(20, 8, 20, 32),
            children: [
              const SectionHeader(
                title: 'Offline inference engine',
                subtitle: 'On-device BirdNET + Dual RBF-SVM pipeline.',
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
                          Icon(
                            _engineInfo?.ready == true
                                ? Icons.offline_pin_rounded
                                : Icons.memory_rounded,
                            color: _engineInfo?.ready == true
                                ? const Color(0xFF2E7D32)
                                : scheme.primary,
                          ),
                          const SizedBox(width: 10),
                          Expanded(
                            child: Text(
                              _checking
                                  ? 'Verifying bundled models...'
                                  : (_engineInfo?.ready == true
                                      ? 'Offline models ready ($classCount species)'
                                      : 'Model initialization pending'),
                              style: theme.textTheme.titleSmall?.copyWith(
                                fontWeight: FontWeight.w800,
                              ),
                            ),
                          ),
                          OutlinedButton.icon(
                            onPressed: _checking ? null : _verifyModels,
                            icon: const Icon(Icons.refresh_rounded, size: 18),
                            label: const Text('Verify'),
                          ),
                        ],
                      ),
                      const SizedBox(height: 10),
                      Text(
                        'No internet connection or external server required. '
                        'Audio is decoded to 48 kHz mono PCM and evaluated locally '
                        'using BirdNET v2.4 + Recording & Window RBF SVMs.',
                        style: theme.textTheme.bodySmall?.copyWith(
                          color: scheme.onSurfaceVariant,
                          height: 1.45,
                        ),
                      ),
                      if (_engineInfo?.error != null) ...[
                        const SizedBox(height: 12),
                        InfoBanner(
                          icon: Icons.error_outline_rounded,
                          color: scheme.error,
                          message: _engineInfo!.error!,
                        ),
                      ],
                    ],
                  ),
                ),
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
                    children: [
                      const _AboutRow(
                        icon: Icons.apps_rounded,
                        label: 'Version',
                        value: '1.0.0 (Offline)',
                      ),
                      const SizedBox(height: 12),
                      const _AboutRow(
                        icon: Icons.location_on_outlined,
                        label: 'Region',
                        value: 'Maharashtra, India',
                      ),
                      const SizedBox(height: 12),
                      _AboutRow(
                        icon: Icons.forest_rounded,
                        label: 'Species scope',
                        value: '$classCount target species',
                      ),
                      const SizedBox(height: 12),
                      const _AboutRow(
                        icon: Icons.memory_rounded,
                        label: 'Model',
                        value: 'BirdNET v2.4 + Dual RBF-SVM',
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 14),
              const InfoBanner(
                message:
                    'Supported formats: .wav, .mp3, .flac, .ogg, and .m4a (up to 10 minutes). '
                    'Occurrence counts estimate separate acoustic bouts separated by >15 seconds.',
              ),
            ],
          ),
        );
      },
    );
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
