import 'package:flutter/material.dart';

import 'pages/root_shell.dart';
import 'services/audio_workspace.dart';
import 'services/history_service.dart';
import 'theme/app_theme.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await AudioWorkspace.cleanupStale();
  await HistoryService.instance.load();
  runApp(const BirdEarApp());
}

class BirdEarApp extends StatelessWidget {
  const BirdEarApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'BirdEar',
      debugShowCheckedModeBanner: false,
      theme: AppTheme.light(),
      darkTheme: AppTheme.dark(),
      themeMode: ThemeMode.system,
      home: const RootShell(),
    );
  }
}
