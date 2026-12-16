import 'package:flutter/material.dart';

import '../models/detection_result.dart';
import '../services/bird_catalog_service.dart';
import '../theme/app_theme.dart';
import '../utils/formatters.dart';
import 'bird_avatar.dart';

class PakshiSpeciesCard extends StatelessWidget {
  const PakshiSpeciesCard({
    super.key,
    required this.species,
    required this.onOpenDetail,
    this.onPlayInterval,
  });

  final SpeciesDetection species;
  final VoidCallback onOpenDetail;
  final void Function(double startSeconds, double endSeconds)? onPlayInterval;

  @override
  Widget build(BuildContext context) {
    final info = BirdCatalogService.instance.lookup(species.species);

    return Card(
      child: InkWell(
        onTap: onOpenDetail,
        borderRadius: BorderRadius.circular(20),
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  BirdAvatar(info: info, size: 102, borderRadius: 16),
                  const SizedBox(width: 14),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          info.commonName,
                          style: AppTheme.serifTitle(fontSize: 21),
                        ),
                        const SizedBox(height: 2),
                        Text(
                          info.scientificName,
                          style: const TextStyle(
                            fontSize: 13.5,
                            fontStyle: FontStyle.italic,
                            color: PakshiColors.textSecondary,
                          ),
                        ),
                        const SizedBox(height: 4),
                        Text(
                          info.pakshiLabel,
                          style: const TextStyle(
                            fontSize: 13,
                            fontWeight: FontWeight.w700,
                            color: PakshiColors.forestPrimary,
                          ),
                        ),
                        const SizedBox(height: 6),
                        Text(
                          info.description,
                          maxLines: 3,
                          overflow: TextOverflow.ellipsis,
                          style: const TextStyle(
                            fontSize: 13,
                            color: PakshiColors.textSecondary,
                            height: 1.35,
                          ),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
              if (species.events.isNotEmpty) ...[
                const SizedBox(height: 14),
                Wrap(
                  spacing: 8,
                  runSpacing: 8,
                  children: species.events.map((ev) {
                    return OutlinedButton.icon(
                      onPressed: onPlayInterval == null
                          ? null
                          : () => onPlayInterval!(ev.startTime, ev.endTime),
                      style: OutlinedButton.styleFrom(
                        backgroundColor: const Color(0xFFF3F0E6),
                        padding: const EdgeInsets.symmetric(
                          horizontal: 14,
                          vertical: 9,
                        ),
                      ),
                      icon: const Icon(
                        Icons.play_arrow_rounded,
                        size: 18,
                        color: PakshiColors.textPrimary,
                      ),
                      label: Text(
                        '${formatClock(ev.startTime)}–${formatClock(ev.endTime)}',
                        style: const TextStyle(
                          fontWeight: FontWeight.w600,
                          color: PakshiColors.textPrimary,
                        ),
                      ),
                    );
                  }).toList(),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}
