import 'dart:math' as math;
import 'dart:typed_data';

class EmbeddingPooler {
  static const int embedDim = 1024;
  static const int pooledDim = 3072; // 3 * 1024: [mean | max | std]
  static const double _eps = 1e-12;

  /// L2-normalizes a vector: v_hat = v / max(||v||_2, 1e-12)
  static Float32List l2Normalize(Float32List vec) {
    double sumSq = 0.0;
    for (int i = 0; i < vec.length; i++) {
      final v = vec[i];
      sumSq += v * v;
    }
    final norm = math.max(math.sqrt(sumSq), _eps);
    final out = Float32List(vec.length);
    for (int i = 0; i < vec.length; i++) {
      out[i] = vec[i] / norm;
    }
    return out;
  }

  /// Pools a sequence of L2-normalized 1024-D segment embeddings into an
  /// L2-normalized 3072-D vector: [Mean(0..1023) | Max(1024..2047) | Std(2048..3071)]
  /// using population standard deviation (ddof = 0) to match NumPy/Python exactly.
  static Float32List poolSegments(List<Float32List> normalizedSegments) {
    if (normalizedSegments.isEmpty) {
      return Float32List(pooledDim);
    }

    final n = normalizedSegments.length;
    final pooled = Float32List(pooledDim);

    for (int d = 0; d < embedDim; d++) {
      double sum = 0.0;
      double maxVal = -double.infinity;
      for (int s = 0; s < n; s++) {
        final val = normalizedSegments[s][d];
        sum += val;
        if (val > maxVal) {
          maxVal = val;
        }
      }
      final mean = sum / n;
      pooled[d] = mean;
      pooled[embedDim + d] = maxVal;
    }

    for (int d = 0; d < embedDim; d++) {
      final mean = pooled[d];
      double sqDiffSum = 0.0;
      for (int s = 0; s < n; s++) {
        final diff = normalizedSegments[s][d] - mean;
        sqDiffSum += diff * diff;
      }
      pooled[2 * embedDim + d] = math.sqrt(sqDiffSum / n);
    }

    return l2Normalize(pooled);
  }
}
