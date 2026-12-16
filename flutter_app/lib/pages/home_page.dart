import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';

import '../models/audio_input.dart';
import '../theme/app_theme.dart';
import '../widgets/pakshi_header.dart';
import 'browse_birds_page.dart';
import 'record_page.dart';
import 'results_page.dart';

class HomePage extends StatefulWidget {
  const HomePage({
    super.key,
    required this.onOpenHistory,
    required this.onOpenSettings,
  });

  final VoidCallback onOpenHistory;
  final VoidCallback onOpenSettings;

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  bool _picking = false;

  Future<void> _pickAudio() async {
    if (_picking) return;
    setState(() => _picking = true);
    try {
      final picked = await FilePicker.pickFile(
        dialogTitle: 'Choose a bird recording',
        type: FileType.custom,
        allowedExtensions: const ['wav', 'mp3', 'flac', 'ogg', 'm4a'],
      );
      if (picked == null) return;

      final filePath = picked.path;
      if (filePath != null && filePath.isNotEmpty) {
        if (!mounted) return;
        await Navigator.of(context).push(
          MaterialPageRoute(
            builder: (_) => ResultsPage.analyze(
              input: AudioInput(filename: picked.name, path: filePath),
            ),
          ),
        );
        return;
      }

      final bytes = await picked.readAsBytes();
      if (bytes.isEmpty) {
        _showMessage('That audio file is empty or unreadable.');
        return;
      }
      if (!mounted) return;
      await Navigator.of(context).push(
        MaterialPageRoute(
          builder: (_) => ResultsPage.analyze(
            input: AudioInput(filename: picked.name, bytes: bytes),
          ),
        ),
      );
    } catch (error) {
      if (!mounted) return;
      _showMessage('Could not read that file: $error');
    } finally {
      if (mounted) setState(() => _picking = false);
    }
  }

  void _openRecord() {
    Navigator.of(context)
        .push(MaterialPageRoute(builder: (_) => const RecordPage()));
  }

  void _openBrowse() {
    Navigator.of(context)
        .push(MaterialPageRoute(builder: (_) => const BrowseBirdsPage()));
  }

  void _showMessage(String message) {
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(SnackBar(content: Text(message)));
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: CustomPaint(
        painter: const PakshiLandscapePainter(includeBottomGrass: true),
        child: SafeArea(
          child: Padding(
            padding: const EdgeInsets.fromLTRB(26, 12, 22, 26),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                // Subtle top-right actions (History & Settings) — zero Online/Server badges
                Row(
                  mainAxisAlignment: MainAxisAlignment.end,
                  children: [
                    IconButton(
                      onPressed: widget.onOpenHistory,
                      icon: const Icon(
                        Icons.history_rounded,
                        color: Color(0xFFDCE8E0),
                      ),
                      tooltip: 'Saved recordings',
                    ),
                    IconButton(
                      onPressed: widget.onOpenSettings,
                      icon: const Icon(
                        Icons.tune_rounded,
                        color: Color(0xFFDCE8E0),
                      ),
                      tooltip: 'Settings',
                    ),
                  ],
                ),
                const SizedBox(height: 12),
                Text(
                  'Pakshi',
                  style: AppTheme.serifTitle(
                    fontSize: 46,
                    color: Colors.white,
                  ),
                ),
                const SizedBox(height: 8),
                const Text(
                  'Who is singing near you?',
                  style: TextStyle(
                    fontSize: 18,
                    color: Color(0xFFE6EFEA),
                    fontWeight: FontWeight.w400,
                  ),
                ),
                const Spacer(),

                // Circular Golden Mic Button
                Center(
                  child: Column(
                    children: [
                      GestureDetector(
                        onTap: _openRecord,
                        child: Container(
                          width: 146,
                          height: 146,
                          decoration: BoxDecoration(
                            shape: BoxShape.circle,
                            color: PakshiColors.sunGold.withValues(alpha: 0.22),
                          ),
                          padding: const EdgeInsets.all(14),
                          child: Container(
                            decoration: const BoxDecoration(
                              shape: BoxShape.circle,
                              color: PakshiColors.sunGold,
                            ),
                            child: const Icon(
                              Icons.mic_rounded,
                              size: 52,
                              color: PakshiColors.forestDark,
                            ),
                          ),
                        ),
                      ),
                      const SizedBox(height: 18),
                      const Text(
                        'Tap to record',
                        style: TextStyle(
                          fontSize: 18,
                          fontWeight: FontWeight.w600,
                          color: Colors.white,
                        ),
                      ),
                    ],
                  ),
                ),
                const SizedBox(height: 28),

                // Outlined Pill Button: "Pick an audio file"
                SizedBox(
                  width: double.infinity,
                  height: 54,
                  child: OutlinedButton.icon(
                    onPressed: _picking ? null : _pickAudio,
                    style: OutlinedButton.styleFrom(
                      backgroundColor: PakshiColors.forestDark.withValues(alpha: 0.72),
                      foregroundColor: Colors.white,
                      side: const BorderSide(color: Color(0xFF9EB5A8), width: 1.3),
                      shape: const StadiumBorder(),
                    ),
                    icon: _picking
                        ? const SizedBox(
                            width: 18,
                            height: 18,
                            child: CircularProgressIndicator(
                              strokeWidth: 2,
                              color: Colors.white,
                            ),
                          )
                        : const Icon(Icons.audio_file_outlined, size: 21),
                    label: Text(
                      _picking ? 'Opening picker...' : 'Pick an audio file',
                      style: const TextStyle(
                        fontSize: 16,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                ),
                const SizedBox(height: 20),

                // Bottom Link: "Pakshi · पक्षी — browse birds"
                Center(
                  child: TextButton.icon(
                    onPressed: _openBrowse,
                    icon: const Icon(
                      Icons.menu_book_rounded,
                      size: 19,
                      color: Color(0xFFE6EFEA),
                    ),
                    label: const Text(
                      'Pakshi · पक्षी — browse birds',
                      style: TextStyle(
                        fontSize: 15,
                        fontWeight: FontWeight.w600,
                        color: Colors.white,
                      ),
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
