import 'dart:async';
import 'dart:math' as math;

import 'package:audioplayers/audioplayers.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';

import '../models/audio_input.dart';
import '../models/detection_result.dart';
import '../theme/app_theme.dart';
import '../utils/formatters.dart';

class AudioPlayerCard extends StatefulWidget {
  const AudioPlayerCard({super.key, required this.input, required this.result});

  final AudioInput input;
  final DetectionResult result;

  @override
  State<AudioPlayerCard> createState() => AudioPlayerCardState();
}

class AudioPlayerCardState extends State<AudioPlayerCard> {
  late final AudioPlayer _player;

  StreamSubscription<PlayerState>? _stateSubscription;
  StreamSubscription<Duration>? _positionSubscription;
  StreamSubscription<Duration>? _durationSubscription;
  StreamSubscription<void>? _completeSubscription;

  Duration _position = Duration.zero;
  Duration? _nativeDuration;
  double? _stopAtSeconds;
  bool _loading = true;
  bool _prepared = false;
  bool _playing = false;
  bool _dragging = false;
  double _dragSeconds = 0;
  String? _error;

  @override
  void initState() {
    super.initState();
    _player = AudioPlayer();
    _stateSubscription = _player.onPlayerStateChanged.listen((state) {
      if (!mounted) return;
      setState(() => _playing = state == PlayerState.playing);
    });
    _positionSubscription = _player.onPositionChanged.listen((position) {
      if (!mounted) return;
      final sec = position.inMilliseconds / 1000.0;
      if (_stopAtSeconds != null && sec >= _stopAtSeconds!) {
        _stopAtSeconds = null;
        unawaited(_player.pause());
      }
      if (!_dragging) {
        setState(() => _position = position);
      }
    });
    _durationSubscription = _player.onDurationChanged.listen((duration) {
      if (!mounted || duration <= Duration.zero) return;
      setState(() => _nativeDuration = duration);
    });
    _completeSubscription = _player.onPlayerComplete.listen((_) {
      if (!mounted) return;
      setState(() {
        _playing = false;
        _stopAtSeconds = null;
        _position = Duration.zero;
      });
    });
    _prepare();
  }

  @override
  void dispose() {
    unawaited(_stateSubscription?.cancel());
    unawaited(_positionSubscription?.cancel());
    unawaited(_durationSubscription?.cancel());
    unawaited(_completeSubscription?.cancel());
    unawaited(_player.dispose());
    super.dispose();
  }

  double get _durationSeconds {
    final native = _nativeDuration;
    if (native != null && native.inMilliseconds > 0) {
      return native.inMilliseconds / 1000.0;
    }
    final fallback = widget.result.durationSeconds;
    return fallback.isFinite && fallback > 0 ? fallback : 0.0;
  }

  double get _positionSeconds => _position.inMilliseconds / 1000.0;
  double get _sliderMax => math.max(_durationSeconds, 0.01);

  Future<void> _prepare() async {
    try {
      await _player.setReleaseMode(ReleaseMode.stop);
      await _player.setSource(_sourceFor(widget.input));
      final duration = await _player.getDuration();
      if (!mounted) return;
      setState(() {
        _loading = false;
        _prepared = true;
        if (duration != null && duration > Duration.zero) {
          _nativeDuration = duration;
        }
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _loading = false;
        _prepared = false;
        _error = 'Audio preview unavailable: $e';
      });
    }
  }

  Source _sourceFor(AudioInput input) {
    final path = input.path;
    if (path != null && path.isNotEmpty) {
      if (kIsWeb || input.isBlobUrl) {
        return UrlSource(path, mimeType: input.mimeType);
      }
      return DeviceFileSource(path, mimeType: input.mimeType);
    }
    final bytes = input.bytes;
    if (bytes != null && bytes.isNotEmpty) {
      return BytesSource(bytes, mimeType: input.mimeType);
    }
    throw StateError('No audio source available.');
  }

  Future<void> playInterval(double startSeconds, double endSeconds) async {
    if (!_prepared) await _prepare();
    if (!_prepared) return;
    final clampedStart = startSeconds.clamp(0.0, _sliderMax);
    _stopAtSeconds = endSeconds > clampedStart ? endSeconds : null;
    final target = Duration(milliseconds: (clampedStart * 1000).round());
    await _player.seek(target);
    if (mounted) {
      setState(() => _position = target);
    }
    await _player.resume();
  }

  Future<void> _toggleFull() async {
    if (_loading) return;
    if (!_prepared) {
      await _prepare();
      if (!_prepared) return;
    }
    _stopAtSeconds = null;
    if (_playing) {
      await _player.pause();
    } else {
      await _player.resume();
    }
  }

  @override
  Widget build(BuildContext context) {
    final activeSeconds = _dragging ? _dragSeconds : _positionSeconds;
    final timeLabel = _playing || activeSeconds > 0.05
        ? '${formatClock(activeSeconds)}–${formatClock(_durationSeconds)}'
        : '0:00–${formatClock(_durationSeconds)}';

    return Container(
      padding: const EdgeInsets.fromLTRB(18, 16, 18, 14),
      decoration: BoxDecoration(
        color: PakshiColors.forestPrimary,
        borderRadius: BorderRadius.circular(22),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              GestureDetector(
                onTap: _toggleFull,
                child: Container(
                  width: 52,
                  height: 52,
                  decoration: const BoxDecoration(
                    shape: BoxShape.circle,
                    color: PakshiColors.sunGold,
                  ),
                  child: _loading
                      ? const Padding(
                          padding: EdgeInsets.all(14),
                          child: CircularProgressIndicator(
                            strokeWidth: 2.5,
                            color: PakshiColors.forestDark,
                          ),
                        )
                      : Icon(
                          _playing ? Icons.pause_rounded : Icons.play_arrow_rounded,
                          color: PakshiColors.forestDark,
                          size: 30,
                        ),
                ),
              ),
              const SizedBox(width: 16),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text(
                      'Play full recording',
                      style: TextStyle(
                        color: Colors.white,
                        fontSize: 17,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                    const SizedBox(height: 3),
                    Text(
                      timeLabel,
                      style: const TextStyle(
                        color: Color(0xFFD5E4DC),
                        fontSize: 14,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),
          const SizedBox(height: 8),
          SliderTheme(
            data: SliderTheme.of(context).copyWith(
              trackHeight: 3.5,
              thumbShape: const RoundSliderThumbShape(enabledThumbRadius: 6),
              overlayShape: const RoundSliderOverlayShape(overlayRadius: 12),
              activeTrackColor: PakshiColors.sunGold,
              inactiveTrackColor: Colors.white.withValues(alpha: 0.25),
              thumbColor: PakshiColors.sunGold,
            ),
            child: Slider(
              min: 0.0,
              max: _sliderMax,
              value: activeSeconds.clamp(0.0, _sliderMax).toDouble(),
              onChanged: (v) {
                setState(() {
                  _dragging = true;
                  _dragSeconds = v;
                });
              },
              onChangeEnd: (v) async {
                _stopAtSeconds = null;
                final target = Duration(milliseconds: (v * 1000).round());
                await _player.seek(target);
                if (!mounted) return;
                setState(() {
                  _dragging = false;
                  _position = target;
                });
              },
            ),
          ),
          if (_error != null)
            Text(
              _error!,
              style: const TextStyle(color: Color(0xFFFFDAD6), fontSize: 12),
            ),
        ],
      ),
    );
  }
}
