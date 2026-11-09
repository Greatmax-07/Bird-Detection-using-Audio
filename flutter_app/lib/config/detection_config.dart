/// Central BirdEar detection configuration.
///
/// These values are the definitive production configuration and must stay in
/// sync with the Python reference (`birdear/detect.py`) and the project `.env`.
class DetectionConfig {
  const DetectionConfig._();

  static const double birdnetWeight = 0.40;
  static const double highThreshold = 0.30;
  static const double lowThreshold = 0.20;
  static const double mergeGapSeconds = 3.0;

  static const double headWeight = 1.0 - birdnetWeight;

  static double fuse(double birdnetProbability, double headProbability) {
    return birdnetWeight * birdnetProbability + headWeight * headProbability;
  }
}
