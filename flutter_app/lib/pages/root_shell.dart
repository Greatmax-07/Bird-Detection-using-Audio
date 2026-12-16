import 'package:flutter/material.dart';

import 'history_page.dart';
import 'home_page.dart';
import 'settings_page.dart';

class RootShell extends StatelessWidget {
  const RootShell({super.key});

  @override
  Widget build(BuildContext context) {
    return HomePage(
      onOpenHistory: () {
        Navigator.of(context).push(
          MaterialPageRoute(builder: (_) => const HistoryPage()),
        );
      },
      onOpenSettings: () {
        Navigator.of(context).push(
          MaterialPageRoute(builder: (_) => const SettingsPage()),
        );
      },
    );
  }
}
