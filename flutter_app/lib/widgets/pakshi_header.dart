import 'package:flutter/material.dart';

import '../theme/app_theme.dart';

class PakshiLandscapePainter extends CustomPainter {
  const PakshiLandscapePainter({this.includeBottomGrass = false});

  final bool includeBottomGrass;

  @override
  void paint(Canvas canvas, Size size) {
    final w = size.width;
    final h = size.height;

    // Base deep forest green
    canvas.drawRect(
      Rect.fromLTWH(0, 0, w, h),
      Paint()..color = PakshiColors.forestPrimary,
    );

    // Back hill wave
    final backHill = Path()
      ..moveTo(0, h * 0.62)
      ..quadraticBezierTo(w * 0.25, h * 0.48, w * 0.55, h * 0.60)
      ..quadraticBezierTo(w * 0.80, h * 0.70, w, h * 0.54)
      ..lineTo(w, h)
      ..lineTo(0, h)
      ..close();
    canvas.drawPath(backHill, Paint()..color = PakshiColors.forestMid.withValues(alpha: 0.75));

    // Front hill wave
    final frontHill = Path()
      ..moveTo(0, h * 0.74)
      ..quadraticBezierTo(w * 0.30, h * 0.84, w * 0.65, h * 0.70)
      ..quadraticBezierTo(w * 0.86, h * 0.62, w, h * 0.72)
      ..lineTo(w, h)
      ..lineTo(0, h)
      ..close();
    canvas.drawPath(frontHill, Paint()..color = PakshiColors.forestLight.withValues(alpha: 0.55));

    // Golden sun circle
    final sunRadius = includeBottomGrass ? w * 0.14 : w * 0.085;
    final sunCenter = includeBottomGrass
        ? Offset(w * 0.79, h * 0.18)
        : Offset(w * 0.84, h * 0.48);
    canvas.drawCircle(
      sunCenter,
      sunRadius,
      Paint()..color = PakshiColors.sunGold,
    );

    // Hanging botanical leaves at top edge
    final leafPaint = Paint()..color = const Color(0xFF4C8C62).withValues(alpha: 0.75);
    final leafAnchorX = includeBottomGrass ? w * 0.06 : w * 0.72;
    for (int i = 0; i < 5; i++) {
      canvas.save();
      canvas.translate(leafAnchorX + i * 24.0, 4);
      canvas.rotate(0.45 + i * 0.06);
      canvas.drawOval(
        const Rect.fromLTWH(0, 0, 14, 34),
        leafPaint,
      );
      canvas.restore();
    }

    // Stylized flying bird silhouettes ("m" arcs)
    final birdPaint = Paint()
      ..color = Colors.white.withValues(alpha: 0.90)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2.4
      ..strokeCap = StrokeCap.round;

    void drawBird(Offset center, double span) {
      final path = Path()
        ..moveTo(center.dx - span, center.dy + span * 0.25)
        ..quadraticBezierTo(
          center.dx - span * 0.5,
          center.dy - span * 0.35,
          center.dx,
          center.dy + span * 0.15,
        )
        ..quadraticBezierTo(
          center.dx + span * 0.5,
          center.dy - span * 0.35,
          center.dx + span,
          center.dy + span * 0.25,
        );
      canvas.drawPath(path, birdPaint);
    }

    if (includeBottomGrass) {
      drawBird(Offset(w * 0.60, h * 0.24), 10);
      drawBird(Offset(w * 0.53, h * 0.28), 13);

      // Foreground grass silhouettes along bottom
      final grassPaint = Paint()..color = PakshiColors.forestDark;
      final grass = Path()..moveTo(0, h);
      const blades = 18;
      final step = w / blades;
      for (int i = 0; i <= blades; i++) {
        final x = i * step;
        final peakY = h - (i.isEven ? 42.0 : 26.0);
        grass.lineTo(x + step * 0.35, peakY);
        grass.lineTo(x + step * 0.75, h - 6);
      }
      grass
        ..lineTo(w, h)
        ..close();
      canvas.drawPath(grass, grassPaint);
    } else {
      drawBird(Offset(w * 0.53, h * 0.56), 9);
      drawBird(Offset(w * 0.60, h * 0.45), 9);
    }
  }

  @override
  bool shouldRepaint(covariant PakshiLandscapePainter oldDelegate) =>
      oldDelegate.includeBottomGrass != includeBottomGrass;
}

class PakshiResultsHeader extends StatelessWidget {
  const PakshiResultsHeader({
    super.key,
    required this.subtitle,
    required this.onBack,
    this.trailing,
  });

  final String subtitle;
  final VoidCallback onBack;
  final Widget? trailing;

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      height: 158,
      width: double.infinity,
      child: CustomPaint(
        painter: const PakshiLandscapePainter(includeBottomGrass: false),
        child: SafeArea(
          bottom: false,
          child: Padding(
            padding: const EdgeInsets.fromLTRB(12, 8, 16, 16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    IconButton(
                      onPressed: onBack,
                      icon: const Icon(Icons.arrow_back_rounded, color: Colors.white),
                      tooltip: 'Back',
                    ),
                    Text(
                      'Pakshi',
                      style: AppTheme.serifTitle(
                        fontSize: 32,
                        color: Colors.white,
                      ),
                    ),
                    const Spacer(),
                    ?trailing,
                  ],
                ),
                Padding(
                  padding: const EdgeInsets.only(left: 48),
                  child: Text(
                    subtitle,
                    style: const TextStyle(
                      color: Color(0xFFE4ECE7),
                      fontSize: 15.5,
                      fontWeight: FontWeight.w500,
                    ),
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
