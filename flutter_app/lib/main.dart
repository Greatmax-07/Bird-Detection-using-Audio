import 'package:flutter/material.dart';

import 'pages/root_shell.dart';
import 'services/bird_catalog_service.dart';
import 'services/history_service.dart';
import 'services/settings_service.dart';
import 'theme/app_theme.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await SettingsService.instance.load();
  await HistoryService.instance.load();
  await BirdCatalogService.instance.ensureLoaded();
  runApp(const PakshiApp());
}

class PakshiApp extends StatelessWidget {
  const PakshiApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Pakshi',
      debugShowCheckedModeBanner: false,
      theme: AppTheme.light(),
      darkTheme: AppTheme.dark(),
      themeMode: ThemeMode.light,
      home: const RootShell(),
    );
  }
}
