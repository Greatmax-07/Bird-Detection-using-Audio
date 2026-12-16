import 'package:flutter/material.dart';

import '../services/bird_catalog_service.dart';

class BirdAvatar extends StatelessWidget {
  const BirdAvatar({
    super.key,
    required this.info,
    this.size = 96,
    this.borderRadius = 16,
  });

  final BirdSpeciesInfo info;
  final double size;
  final double borderRadius;

  @override
  Widget build(BuildContext context) {
    if (info.hasBundledImage && info.assetImage.isNotEmpty) {
      return ClipRRect(
        borderRadius: BorderRadius.circular(borderRadius),
        child: Image.asset(
          info.assetImage,
          width: size,
          height: size,
          fit: BoxFit.cover,
        ),
      );
    }

    final base = info.trackColor;
    return Container(
      width: size,
      height: size,
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(borderRadius),
        gradient: LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: [
            base.withValues(alpha: 0.22),
            base.withValues(alpha: 0.45),
          ],
        ),
      ),
      child: Stack(
        alignment: Alignment.center,
        children: [
          Positioned(
            right: -8,
            bottom: -8,
            child: CircleAvatar(
              radius: size * 0.34,
              backgroundColor: base.withValues(alpha: 0.16),
            ),
          ),
          Icon(
            Icons.flutter_dash_rounded,
            size: size * 0.44,
            color: base,
          ),
        ],
      ),
    );
  }
}
