import 'package:birdear/config/detection_config.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('production detection parameters are exact', () {
    expect(DetectionConfig.birdnetWeight, 0.40);
    expect(DetectionConfig.highThreshold, 0.30);
    expect(DetectionConfig.lowThreshold, 0.20);
    expect(DetectionConfig.mergeGapSeconds, 3.0);
    expect(DetectionConfig.headWeight, 0.60);
  });

  test('fusion uses the required fixed blend', () {
    expect(DetectionConfig.fuse(1, 0), closeTo(0.40, 1e-12));
    expect(DetectionConfig.fuse(0, 1), closeTo(0.60, 1e-12));
    expect(DetectionConfig.fuse(0.8, 0.2), closeTo(0.44, 1e-12));
    expect(DetectionConfig.fuse(0.5, 0.5), closeTo(0.5, 1e-12));
  });
}
