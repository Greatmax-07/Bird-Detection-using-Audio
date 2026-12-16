import 'package:flutter/material.dart';

class PakshiColors {
  static const forestDark = Color(0xFF173D2B);
  static const forestPrimary = Color(0xFF1E4D36);
  static const forestMid = Color(0xFF286043);
  static const forestLight = Color(0xFF347350);

  static const sunGold = Color(0xFFF4C44E);
  static const sunGoldDark = Color(0xFFD9A62E);

  static const creamBg = Color(0xFFF5F3EB);
  static const cardSurface = Color(0xFFFAF9F5);
  static const cardBorder = Color(0xFFE5E1D5);

  static const textPrimary = Color(0xFF182A20);
  static const textSecondary = Color(0xFF526358);
  static const textMuted = Color(0xFF7B8A80);

  static const matchHighBg = Color(0xFFDDF0DF);
  static const matchHighText = Color(0xFF1E5631);
  static const matchMidBg = Color(0xFFFCEBC2);
  static const matchMidText = Color(0xFF7C4D0B);
}

class AppTheme {
  static ThemeData light() {
    const scheme = ColorScheme(
      brightness: Brightness.light,
      primary: PakshiColors.forestPrimary,
      onPrimary: Colors.white,
      primaryContainer: PakshiColors.matchHighBg,
      onPrimaryContainer: PakshiColors.forestDark,
      secondary: PakshiColors.sunGold,
      onSecondary: PakshiColors.forestDark,
      secondaryContainer: PakshiColors.matchMidBg,
      onSecondaryContainer: PakshiColors.forestDark,
      tertiary: PakshiColors.forestMid,
      onTertiary: Colors.white,
      error: Color(0xFFB3261E),
      onError: Colors.white,
      surface: PakshiColors.creamBg,
      onSurface: PakshiColors.textPrimary,
      surfaceContainerHighest: Color(0xFFEAE6D9),
      onSurfaceVariant: PakshiColors.textSecondary,
      outline: PakshiColors.cardBorder,
      outlineVariant: Color(0xFFD9D4C5),
    );

    return ThemeData(
      useMaterial3: true,
      colorScheme: scheme,
      scaffoldBackgroundColor: PakshiColors.creamBg,
      appBarTheme: const AppBarTheme(
        backgroundColor: PakshiColors.forestPrimary,
        foregroundColor: Colors.white,
        elevation: 0,
        centerTitle: false,
      ),
      cardTheme: CardThemeData(
        color: PakshiColors.cardSurface,
        elevation: 0,
        margin: EdgeInsets.zero,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(20),
          side: const BorderSide(color: PakshiColors.cardBorder),
        ),
      ),
      filledButtonTheme: FilledButtonThemeData(
        style: FilledButton.styleFrom(
          backgroundColor: PakshiColors.forestPrimary,
          foregroundColor: Colors.white,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(16),
          ),
        ),
      ),
      outlinedButtonTheme: OutlinedButtonThemeData(
        style: OutlinedButton.styleFrom(
          foregroundColor: PakshiColors.forestPrimary,
          side: const BorderSide(color: PakshiColors.cardBorder),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(14),
          ),
        ),
      ),
    );
  }

  static ThemeData dark() => light();

  static TextStyle serifTitle({
    double fontSize = 24,
    Color color = PakshiColors.textPrimary,
    FontWeight fontWeight = FontWeight.w700,
    double height = 1.15,
  }) {
    return TextStyle(
      fontFamily: 'serif',
      fontSize: fontSize,
      fontWeight: fontWeight,
      color: color,
      height: height,
      letterSpacing: -0.3,
    );
  }
}
