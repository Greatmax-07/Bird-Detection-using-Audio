import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../models/detection_result.dart';
import '../services/bird_catalog_service.dart';
import '../theme/app_theme.dart';
import '../utils/formatters.dart';

class SoundscapeCard extends StatelessWidget {
  const SoundscapeCard({super.key, required this.result});

  final DetectionResult result;

  @override
  Widget build(BuildContext context) {
    final total = math.max(result.durationSeconds, 0.01);
    final speciesList = result.speciesDetected;
    final rowCount = math.max(1, speciesList.length);

    return Card(
      child: Padding(
        padding: const EdgeInsets.fromLTRB(18, 16, 18, 18),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                const Text(
                  'Soundscape',
                  style: TextStyle(
                    fontSize: 16,
                    fontWeight: FontWeight.w700,
                    color: PakshiColors.textPrimary,
                  ),
                ),
                const Spacer(),
                Text(
                  formatClock(result.durationSeconds),
                  style: const TextStyle(
                    fontSize: 15,
                    fontWeight: FontWeight.w600,
                    color: PakshiColors.textSecondary,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 14),
            if (speciesList.isEmpty)
              Container(
                height: 8,
                decoration: BoxDecoration(
                  color: const Color(0xFF4CA638),
                  borderRadius: BorderRadius.circular(999),
                ),
              )
            else
              Column(
                children: List.generate(rowCount, (index) {
                  final sp = speciesList[index];
                  final info = BirdCatalogService.instance.lookup(sp.species);
                  return Padding(
                    padding: EdgeInsets.only(bottom: index == rowCount - 1 ? 0 : 8),
                    child: SizedBox(
                      height: 8,
                      child: LayoutBuilder(
                        builder: (context, constraints) {
                          final width = constraints.maxWidth;
                          return Stack(
                            children: [
                              Container(
                                width: width,
                                height: 8,
                                decoration: BoxDecoration(
                                  color: const Color(0xFFE5E0D3),
                                  borderRadius: BorderRadius.circular(999),
                                ),
                              ),
                              for (final ev in sp.events)
                                Positioned(
                                  left: ((ev.startTime / total).clamp(0.0, 1.0)) * width,
                                  width: math.max(
                                    6.0,
                                    (((ev.endTime - ev.startTime) / total).clamp(0.0, 1.0)) * width,
                                  ),
                                  top: 0,
                                  bottom: 0,
                                  child: Container(
                                    decoration: BoxDecoration(
                                      color: info.trackColor,
                                      borderRadius: BorderRadius.circular(999),
                                    ),
                                  ),
                                ),
                            ],
                          );
                        },
                      ),
                    ),
                  );
                }),
              ),
          ],
        ),
      ),
    );
  }
}
