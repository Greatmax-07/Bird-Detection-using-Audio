const int kTargetSampleRate = 48000;
const int kInferenceWindowSamples = 3 * kTargetSampleRate;
const int kMinInferenceWindowSamples = kInferenceWindowSamples ~/ 2;

const double kMaxAudioDurationSeconds = 900.0;

/// Codec delay/padding can add a fraction of a second to the decoded length of
/// an otherwise 10-minute file. Only this small tolerance is accepted.
const double kAudioDurationToleranceSeconds = 0.25;
const double kMaxDecodedDurationSeconds =
    kMaxAudioDurationSeconds + kAudioDurationToleranceSeconds;

/// Number of 3-second inference windows, matching birdnetlib's
/// `process_audio_data`: full windows, plus one zero-padded window when the
/// final remainder is at least 1.5 seconds.
int inferenceWindowCount(int totalSamples) {
  if (totalSamples <= 0) return 0;
  final fullWindows = totalSamples ~/ kInferenceWindowSamples;
  final remainder = totalSamples % kInferenceWindowSamples;
  return fullWindows + (remainder >= kMinInferenceWindowSamples ? 1 : 0);
}

bool isDurationWithinLimit(double seconds) {
  return seconds.isFinite &&
      seconds > 0 &&
      seconds <= kMaxDecodedDurationSeconds;
}

void validateAudioDuration(double seconds) {
  if (!seconds.isFinite || seconds <= 0) {
    throw const FormatException(
      'The recording does not contain any usable audio.',
    );
  }
  if (seconds > kMaxDecodedDurationSeconds) {
    throw const FormatException(
      'Audio is longer than the 15-minute maximum (900 seconds). '
      'Please select a shorter recording.',
    );
  }
}
