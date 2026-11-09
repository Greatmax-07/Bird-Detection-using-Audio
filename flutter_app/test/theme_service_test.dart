import 'package:birdear/services/theme_service.dart';
import 'package:birdear/theme/app_theme.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';

void main() {
  setUp(() async {
    SharedPreferences.setMockInitialValues({});
    await ThemeService.instance.load();
  });

  test('theme choice is persisted and restored', () async {
    expect(ThemeService.instance.themeMode, ThemeMode.system);

    await ThemeService.instance.setThemeMode(ThemeMode.dark);
    expect(ThemeService.instance.themeMode, ThemeMode.dark);

    final prefs = await SharedPreferences.getInstance();
    expect(prefs.getString('birdear.theme_mode'), 'dark');

    await ThemeService.instance.load();
    expect(ThemeService.instance.themeMode, ThemeMode.dark);

    await ThemeService.instance.setThemeMode(ThemeMode.light);
    await ThemeService.instance.load();
    expect(ThemeService.instance.themeMode, ThemeMode.light);
  });

  test('theme changes apply immediately without restarting', () async {
    var notifications = 0;
    void listener() => notifications++;
    ThemeService.instance.addListener(listener);
    addTearDown(() => ThemeService.instance.removeListener(listener));

    await ThemeService.instance.setThemeMode(ThemeMode.dark);
    expect(notifications, greaterThan(0));
    expect(ThemeService.instance.themeMode, ThemeMode.dark);
  });

  testWidgets('MaterialApp follows the stored theme mode', (tester) async {
    await tester.pumpWidget(
      AnimatedBuilder(
        animation: ThemeService.instance,
        builder: (context, _) {
          return MaterialApp(
            theme: AppTheme.light(),
            darkTheme: AppTheme.dark(),
            themeMode: ThemeService.instance.themeMode,
            home: Builder(
              builder: (context) {
                return Text('brightness:${Theme.of(context).brightness.name}');
              },
            ),
          );
        },
      ),
    );

    expect(find.text('brightness:light'), findsOneWidget);

    await ThemeService.instance.setThemeMode(ThemeMode.dark);
    await tester.pumpAndSettle();

    expect(find.text('brightness:dark'), findsOneWidget);
  });
}
