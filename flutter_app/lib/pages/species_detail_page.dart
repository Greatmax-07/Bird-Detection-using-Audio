import 'package:flutter/material.dart';

import '../models/detection_result.dart';
import '../services/bird_catalog_service.dart';
import '../theme/app_theme.dart';
import '../utils/formatters.dart';
import '../widgets/bird_avatar.dart';

class SpeciesDetailPage extends StatelessWidget {
  const SpeciesDetailPage({
    super.key,
    required this.info,
    this.detection,
    this.onPlayInterval,
  });

  final BirdSpeciesInfo info;
  final SpeciesDetection? detection;
  final void Function(double startSeconds, double endSeconds)? onPlayInterval;

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: PakshiColors.creamBg,
      body: CustomScrollView(
        slivers: [
          SliverToBoxAdapter(
            child: Stack(
              children: [
                SizedBox(
                  height: 310,
                  width: double.infinity,
                  child: BirdAvatar(
                    info: info,
                    size: 310,
                    borderRadius: 0,
                  ),
                ),
                SafeArea(
                  child: Padding(
                    padding: const EdgeInsets.all(14),
                    child: Material(
                      color: PakshiColors.cardSurface.withValues(alpha: 0.92),
                      shape: const CircleBorder(),
                      child: IconButton(
                        onPressed: () => Navigator.of(context).pop(),
                        icon: const Icon(
                          Icons.arrow_back_rounded,
                          color: PakshiColors.textPrimary,
                        ),
                      ),
                    ),
                  ),
                ),
              ],
            ),
          ),
          SliverPadding(
            padding: const EdgeInsets.fromLTRB(22, 22, 22, 36),
            sliver: SliverList(
              delegate: SliverChildListDelegate([
                Text(
                  info.commonName,
                  style: AppTheme.serifTitle(fontSize: 30),
                ),
                const SizedBox(height: 6),
                Text(
                  info.scientificName,
                  style: const TextStyle(
                    fontSize: 16,
                    fontStyle: FontStyle.italic,
                    color: PakshiColors.textSecondary,
                  ),
                ),
                const SizedBox(height: 6),
                Text(
                  info.pakshiDetailLabel,
                  style: const TextStyle(
                    fontSize: 15,
                    fontWeight: FontWeight.w700,
                    color: PakshiColors.forestPrimary,
                  ),
                ),
                const SizedBox(height: 16),
                Text(
                  info.description,
                  style: const TextStyle(
                    fontSize: 15.5,
                    height: 1.5,
                    color: PakshiColors.textPrimary,
                  ),
                ),
                const SizedBox(height: 22),

                // 2x2 Metadata Grid
                Row(
                  children: [
                    Expanded(
                      child: _InfoTile(label: 'Size', value: info.size),
                    ),
                    const SizedBox(width: 12),
                    Expanded(
                      child: _InfoTile(
                        label: 'Status (IUCN)',
                        value: info.iucnStatus,
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 12),
                Row(
                  children: [
                    Expanded(
                      child: _InfoTile(label: 'Habitat', value: info.habitat),
                    ),
                    const SizedBox(width: 12),
                    Expanded(
                      child: _InfoTile(label: 'Diet', value: info.diet),
                    ),
                  ],
                ),

                if (detection != null && detection!.events.isNotEmpty) ...[
                  const SizedBox(height: 24),
                  Container(
                    padding: const EdgeInsets.all(18),
                    decoration: BoxDecoration(
                      color: PakshiColors.forestPrimary,
                      borderRadius: BorderRadius.circular(20),
                    ),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          'Heard in your recording',
                          style: AppTheme.serifTitle(
                            fontSize: 20,
                            color: Colors.white,
                          ),
                        ),
                        const SizedBox(height: 12),
                        Wrap(
                          spacing: 10,
                          runSpacing: 10,
                          children: detection!.events.map((ev) {
                            return FilledButton.icon(
                              onPressed: onPlayInterval == null
                                  ? null
                                  : () {
                                      Navigator.of(context).pop();
                                      onPlayInterval!(ev.startTime, ev.endTime);
                                    },
                              style: FilledButton.styleFrom(
                                backgroundColor: PakshiColors.sunGold,
                                foregroundColor: PakshiColors.forestDark,
                              ),
                              icon: const Icon(Icons.play_arrow_rounded),
                              label: Text(
                                '${formatClock(ev.startTime)}–${formatClock(ev.endTime)}',
                                style: const TextStyle(fontWeight: FontWeight.w700),
                              ),
                            );
                          }).toList(),
                        ),
                      ],
                    ),
                  ),
                ],
              ]),
            ),
          ),
        ],
      ),
    );
  }
}

class _InfoTile extends StatelessWidget {
  const _InfoTile({required this.label, required this.value});

  final String label;
  final String value;

  @override
  Widget build(BuildContext context) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              label,
              style: const TextStyle(
                fontSize: 12.5,
                color: PakshiColors.textMuted,
                fontWeight: FontWeight.w600,
              ),
            ),
            const SizedBox(height: 6),
            Text(
              value,
              style: const TextStyle(
                fontSize: 15.5,
                fontWeight: FontWeight.w700,
                color: PakshiColors.textPrimary,
                height: 1.25,
              ),
            ),
          ],
        ),
      ),
    );
  }
}
