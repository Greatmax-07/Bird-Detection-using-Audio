import 'dart:io';
import 'dart:math';

import 'package:path_provider/path_provider.dart';

/// Owns the application's temporary analysis files.
///
/// Only files created by BirdEar inside its own cache directory are removed.
/// User-selected recordings in Downloads, SD cards, or other external
/// locations are never touched.
class AudioWorkspace {
  AudioWorkspace._(this.directory);

  static const String _rootFolder = 'birdear_analysis';
  static const String _recordingPrefix = 'birdear_';
  static const String _pcmPrefix = 'pcm_';

  final Directory directory;

  static Future<Directory> _cacheRoot() async {
    final temp = await getTemporaryDirectory();
    return Directory('${temp.path}/$_rootFolder');
  }

  static Future<AudioWorkspace> create() async {
    final root = await _cacheRoot();
    await root.create(recursive: true);
    final nonce = Random().nextInt(1 << 32).toRadixString(16);
    final directory = Directory(
      '${root.path}/analysis_${DateTime.now().microsecondsSinceEpoch}_$nonce',
    );
    await directory.create(recursive: true);
    return AudioWorkspace._(directory);
  }

  String newPcmPath() {
    final nonce = Random().nextInt(1 << 32).toRadixString(16);
    return '${directory.path}/$_pcmPrefix${DateTime.now().microsecondsSinceEpoch}_$nonce.pcm';
  }

  Future<void> dispose() async {
    try {
      if (await directory.exists()) {
        await directory.delete(recursive: true);
      }
    } catch (_) {
      // Cleanup is best-effort; startup cleanup will retry stale files.
    }
  }

  /// Removes leftovers from a previous process that was killed or crashed.
  static Future<void> cleanupStale() async {
    try {
      final root = await _cacheRoot();
      if (await root.exists()) {
        await root.delete(recursive: true);
      }
    } catch (_) {
      // Cache cleanup must never prevent the app from starting.
    }

    try {
      final temp = await getTemporaryDirectory();
      await for (final entity in temp.list(followLinks: false)) {
        if (entity is! File) continue;
        final name = entity.uri.pathSegments.isEmpty
            ? ''
            : entity.uri.pathSegments.last;
        if (name.startsWith(_recordingPrefix) && name.endsWith('.wav')) {
          await entity.delete().catchError((_) => entity);
        }
      }
    } catch (_) {
      // Best effort only.
    }
  }

  /// Deletes a recording created by BirdEar (for example by RecordPage).
  ///
  /// The path must be inside the application cache directory and use BirdEar's
  /// recording prefix, so an imported user file can never match.
  static Future<void> deleteAppOwnedRecording(String? path) async {
    if (path == null || path.isEmpty) return;
    try {
      final temp = await getTemporaryDirectory();
      final tempPath = _normalize(temp.path);
      final filePath = _normalize(path);
      if (!filePath.startsWith('$tempPath/')) return;
      final name = path.split(Platform.pathSeparator).last;
      if (!name.startsWith(_recordingPrefix) || !name.endsWith('.wav')) {
        return;
      }
      final file = File(path);
      if (await file.exists()) {
        await file.delete();
      }
    } catch (_) {
      // Best effort only.
    }
  }

  static String _normalize(String path) {
    var value = path.replaceAll('\\', '/');
    while (value.endsWith('/') && value.length > 1) {
      value = value.substring(0, value.length - 1);
    }
    return value;
  }
}
